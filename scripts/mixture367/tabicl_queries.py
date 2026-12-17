"""Private per-query diagnostics for the transformer on the local #367 development panel."""

import hashlib
import json
import os

import numpy as np
import torch

from r0.modules import comparison
from r0.modules.comparison.lib.arena_scores import top_label_ece

VERSION = "r0-367-tabicl-queries-v1"
INTERVAL = (0.05, 0.95)


@torch.inference_mode()
def predict(net, view):
    """The predictor receives exactly the inference view, without query labels."""
    result = net(view)
    if result.query_ids != view.query_ids or result.classes != view.classes:
        raise ValueError("prediction order changed")
    if result.classes:
        logits = result.raw[:, : len(result.classes)]
        return dict(values=result.values.tolist(), logits=logits.tolist())
    indices = [result.levels.index(q) for q in INTERVAL]
    return dict(values=result.values[:, 0].tolist(), bounds=result.quantiles[:, indices].tolist())


def analyze(episode, record):
    view = episode.predictor_view()
    classes = list(view.classes)
    ids = list(view.query_ids)
    truth = list(episode.query_targets)
    y = np.asarray(record["values"], dtype=np.float64)
    scores = comparison.score(view.task_type, classes, ids, truth, record["query_ids"], y)
    if classes:
        logits = torch.tensor(record["logits"], dtype=torch.float32)
        if (
            tuple(logits.shape) != y.shape
            or not torch.isfinite(logits).all()
            or not np.array_equal(logits.softmax(-1).numpy(), y)
        ):
            raise ValueError("logits disagree with probabilities")
        target = torch.tensor([classes.index(t) for t in truth])
        loss = torch.nn.functional.cross_entropy(logits.double(), target).item()
        scores.update(log_loss=loss, ece=top_label_ece(classes, truth, y))
    else:
        bounds = np.asarray(record["bounds"], dtype=np.float64)
        if (
            bounds.shape != (len(ids), 2)
            or not np.isfinite(bounds).all()
            or (bounds[:, 0] > bounds[:, 1]).any()
        ):
            raise ValueError("invalid regression bounds")
        covered = (bounds[:, 0] <= truth) & (truth <= bounds[:, 1])
        scores["coverage90"] = float(covered.mean())
    return dict(error=scores["brier" if classes else "rmse"], **scores)


def dataset(table, net, *, saved=None):
    e = table.episode
    view = e.predictor_view()
    identity = dict(
        did=table.spec.did,
        task=e.task_type,
        source_sha256=e.source_task_id,
        split_sha256=e.episode_id,
    )
    private = dict(identity, classes=list(view.classes), query_ids=list(view.query_ids))
    if saved is not None:
        if any(saved[k] != v for k, v in private.items()):
            raise ValueError("unmatched query identities")
        private = saved
    else:
        private.update(predict(net, view))
    return dict(
        identity,
        context=view.context_count,
        queries=len(view.query_ids),
        **analyze(e, private),
    ), private


def encode(metadata, records):
    payload = dict(version=VERSION, model=metadata, datasets=records)
    return json.dumps(payload, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()


def write(path, metadata, records):
    contents = encode(metadata, records)
    with os.fdopen(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "wb") as stream:
        stream.write(contents)
    return hashlib.sha256(contents).hexdigest()


def read(path, metadata, expected):
    contents = path.read_bytes()
    if hashlib.sha256(contents).hexdigest() != expected:
        raise ValueError("private query digest changed")
    data = json.loads(contents)
    if data["version"] != VERSION or data["model"] != metadata:
        raise ValueError("private results belong to a different checkpoint")
    return data["datasets"]


def measure_panel(panel, tables, net, metadata, path, *, replay=None):
    if len(panel) != 48 or len({d.did for d in panel}) != 48:
        raise ValueError("incomplete development panel")
    previous = read(path, metadata, replay) if replay is not None else [None] * len(panel)
    results, private = [], []
    for i, (spec, saved) in enumerate(zip(panel, previous, strict=True), 1):
        row, detail = dataset(comparison.arena_table(tables, spec), net, saved=saved)
        results.append(row)
        private.append(detail)
        print(f"development={i}/48 task={row['task']} error={row['error']:.6g}", flush=True)
    digest = replay if replay is not None else write(path, metadata, private)
    return dict(rows=results, private_sha256=digest, diagnostic_only=True)
