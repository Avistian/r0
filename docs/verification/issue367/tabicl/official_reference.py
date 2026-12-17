"""Run one frozen upstream TabICLv2 predictor per task on local #367 development episodes.

Use an isolated environment with tabicl==2.2.1 and the pinned files on disk.
No network access or changes to r0's dependencies are needed for evaluation.
"""

import argparse
import hashlib
import importlib.metadata
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from mixture367 import tabicl_queries as queries
from mixture367.evaluate_arena import PANEL

from r0.modules import comparison
from r0.modules.comparison.lib.arena_scores import top_label_ece

REVISION = "4dcd344ece2c00be9e831fdd35bed57b5ad83e19"
CHECKPOINTS = {
    "classifier": "bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0",
    "regressor": "0db9cb538f114e79026bf08f45f41ad8dd7ad2de2aaca9a5ca8cd3bd9748ae7a",
}
OPTIONS = dict(
    n_estimators=1,
    batch_size=1,
    norm_methods=["none"],
    feat_shuffle_method="none",
    allow_auto_download=False,
    device="cpu",
    use_amp=False,
    use_fa3=False,
    kv_cache=False,
    offload_mode=False,
    n_jobs=1,
    random_state=42,
)
CLASS_OPTIONS = dict(
    support_many_classes=False,
    class_shuffle_method="none",
    softmax_temperature=0.9,
)


def no_network(event, args):
    if event in ("socket.connect", "socket.bind", "socket.getaddrinfo", "socket.sendto"):
        raise PermissionError("offline evaluation only")


def weights(root, role):
    path = root / f"tabicl-{role}-v2-20260212.ckpt"
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != CHECKPOINTS[role]:
            raise ValueError(f"{role} checkpoint does not match the pinned release")
    return path


def metadata():
    return dict(
        release=REVISION,
        checkpoints=CHECKPOINTS,
        options=OPTIONS,
        classification=CLASS_OPTIONS,
        versions={
            k: importlib.metadata.version(k)
            for k in (
                "tabicl",
                "torch",
                "scikit-learn",
                "numpy",
                "pandas",
                "pyarrow",
                "scipy",
                "einops",
            )
        },
        panel_sha256=hashlib.sha256(PANEL.read_bytes()).hexdigest(),
    )


def frame(features, rows):
    import pandas as pd

    return pd.DataFrame(
        {
            f.name: pd.Series(
                [np.nan if r.values[j] is None else r.values[j] for r in rows],
                dtype=object if f.kind == "categorical" else np.float64,
            )
            for j, f in enumerate(features)
        }
    )


@torch.inference_mode()
def predict(view, paths):
    from tabicl import TabICLClassifier, TabICLRegressor

    estimator = (
        TabICLClassifier(model_path=paths["classifier"], **OPTIONS, **CLASS_OPTIONS)
        if view.classes
        else TabICLRegressor(model_path=paths["regressor"], **OPTIONS)
    )
    estimator.fit(frame(view.features, view.context), np.asarray(view.context_targets))
    configs = estimator.ensemble_generator_.ensemble_configs_
    if sum(map(len, configs.values())) != 1 or list(configs) != ["none"]:
        raise ValueError("unexpected number or type of inference views")
    x = frame(view.features, view.queries)
    if view.classes:
        if tuple(estimator.classes_) != view.classes:
            raise ValueError("class ordering differs")
        return dict(values=estimator.predict_proba(x).tolist())
    y = estimator.predict(x, output_type=["mean", "quantiles"], alphas=[0.05, 0.95])
    return dict(values=y["mean"].tolist(), bounds=y["quantiles"].tolist())


def analyze(episode, record):
    if not episode.classes:
        return queries.analyze(episode, record)
    classes, truth = list(episode.classes), list(episode.query_targets)
    y = np.asarray(record["values"], dtype=np.float64)
    scores = comparison.score(
        episode.task_type,
        classes,
        list(episode.predictor_view().query_ids),
        truth,
        record["query_ids"],
        y,
    )
    truth_prob = y[np.arange(len(y)), [classes.index(t) for t in truth]]
    if np.any(truth_prob <= 0):
        raise ValueError("nonfinite cross entropy without probability repair")
    return dict(
        error=scores["brier"],
        log_loss=float(-np.log(truth_prob).mean()),
        ece=top_label_ece(classes, truth, y),
        **scores,
    )


def dataset(table, paths, saved):
    episode = table.episode
    view = episode.predictor_view()
    identity = dict(
        did=table.spec.did,
        task=view.task_type,
        source_sha256=episode.source_task_id,
        split_sha256=episode.episode_id,
    )
    header = dict(identity, classes=list(view.classes), query_ids=list(view.query_ids))
    if saved is not None:
        if any(saved[k] != v for k, v in header.items()):
            raise ValueError("wrong official reference queries")
        record = saved
    else:
        record = dict(header, **predict(view, paths))
    return dict(
        identity,
        context=view.context_count,
        queries=len(view.query_ids),
        **analyze(episode, record),
    ), record


def evaluate(tables, root, out, *, verify=False):
    panel = comparison.arena_panel(PANEL)
    if len(panel) != 48 or len({d.did for d in panel}) != 48:
        raise ValueError("expected 48 local datasets")
    if importlib.metadata.version("tabicl") != "2.2.1":
        raise ValueError("expected pinned upstream package")
    paths = {k: weights(root, k) for k in CHECKPOINTS}
    meta = metadata()
    file = out / "reference.json"
    if file.exists() and not verify:
        raise ValueError("complete reference already exists")
    private = out / "private"
    private.mkdir(parents=True, exist_ok=True, mode=0o700)
    summary = dict(diagnostic_only=True, split="development", model=meta, rows=[], hashes=[])
    for i, desc in enumerate(panel, 1):
        start = time.monotonic()
        path = private / f"{desc.did}.json"
        table = comparison.arena_table(tables, desc)
        saved = None
        if verify or path.exists():
            digest = path.with_suffix(".sha256").read_text().strip()
            [saved] = queries.read(path, meta, digest)
        row, record = dataset(table, paths, saved)
        if saved is None:
            digest = queries.write(path, meta, [record])
            with path.with_suffix(".sha256").open("x") as stream:
                print(digest, file=stream)
        summary["hashes"].append(digest)
        summary["rows"].append(row)
        print(
            f"development={i}/48 task={row['task']} error={row['error']:.6g} "
            f"seconds={time.monotonic() - start:.2f}",
            flush=True,
        )
    if verify:
        if json.loads(file.read_bytes()) != summary:
            raise ValueError("official scores changed on private query replay")
        print("verified official reference on 48 local datasets")
    else:
        with file.open("x") as stream:
            json.dump(summary, stream, allow_nan=False, sort_keys=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", required=True, type=Path)
    parser.add_argument("--checkpoints", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    sys.addaudithook(no_network)
    evaluate(args.tables, args.checkpoints, args.out, verify=args.verify)
