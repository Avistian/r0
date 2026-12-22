"""Local ranking diagnostics on the same saved weights, splits and development cap."""

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from statistics import fmean

import numpy as np
import torch
from graph_supply import dev_panel, dev_worker, on_track, review_rules

VERSION = "rehearsal-roc-v1"
TASKS = ("binary", "multiclass")
# The classification projection of the validated 96-split scope A panel.
GRID = "931b5a104242e42f8c1fbf0e851414f609313aa7ad72047bf2c94842dc422540"


def rank(classes, truth, logits):
    """ROC AUC via direct pair comparison. Undefined class contrasts stay absent."""
    x = np.asarray(logits, dtype=np.float64)
    k = len(classes)
    if k < 2 or x.shape != (len(truth), k) or not np.isfinite(x).all():
        raise ValueError("invalid ranking data")
    y = np.array([classes.index(t) for t in truth])
    x = x - x.max(axis=1, keepdims=True)
    probability = x - np.logaddexp.reduce(x, axis=1, keepdims=True)
    results = []
    for i in [1] if k == 2 else range(k):
        # For binary data the exact log odds preserve ties across common shifts.
        z = x[:, 1] - x[:, 0] if k == 2 else probability[:, i]
        pos, neg = z[y == i, None], z[y != i][None]
        if not pos.size or not neg.size:
            results.append(None)
            continue
        results.append(float(((pos > neg) + 0.5 * (pos == neg)).mean()))
    return results


def pool(rows):
    by = defaultdict(list)
    undefined = missing = 0
    for row in rows:
        scores = [v for v in row["values"] if v is not None]
        if any(not 0 <= v <= 1 for v in scores):
            raise ValueError("invalid ROC AUC")
        missing += len(row["values"]) - len(scores)
        if scores:
            by[row["number"]].append(fmean(scores))
        else:
            undefined += 1
    if not by:
        raise ValueError("no defined ROC AUC")
    return dict(
        auc=fmean(fmean(v) for v in by.values()),
        datasets=len(by),
        splits=sum(map(len, by.values())),
        undefined_splits=undefined,
        undefined_classes=missing,
    )


def measure(tables, heads, *, capture=None):
    """Compute standard scores and ROC AUC from a single prediction per split."""
    start = time.monotonic()
    rows, ranking = [], []
    for i, split, episode in dev_panel.episodes(tables, "A"):
        view = episode.predictor_view()
        x = dev_panel.predict(heads[bool(view.classes)], view)
        y = episode.query_targets
        scores = dev_panel.metrics(view.context_targets, view.classes, y, x)
        meta = dict(
            number=i,
            split=split,
            task=view.task_type,
            identity=episode.episode_id,
            context=view.context_count,
        )
        rows.append(dict(**meta, **scores))
        if capture is not None:
            from .scorecard import diagnostics

            detail = diagnostics(view.context_targets, view.classes, y, x)
            capture.append(dict(**meta, **scores, **detail))
        if view.classes:
            ranking.append(dict(**meta, values=rank(view.classes, y, x)))
        if split == 1:
            print(
                f"stage=validation scope=A datasets={len(rows) // 2} "
                f"seconds={time.monotonic() - start:.3f}",
                flush=True,
            )
    scores = dict(**dev_panel.summarize(rows, "A"), seconds=time.monotonic() - start)
    review_rules.validate(scores, "A")
    return scores, ranking


def summary(sha, rows):
    expected = [
        (i, spec.task, split)
        for i, spec in dev_panel.descriptors("A")
        if spec.task in TASKS
        for split in review_rules.SPLITS
    ]
    if [(r["number"], r["task"], r["split"]) for r in rows] != expected:
        raise ValueError("missing development rankings")
    layout = [
        (r["number"], r["task"], r["split"], r["context"], r["identity"], len(r["values"]))
        for r in rows
    ]
    if review_rules.digest(layout) != GRID:
        raise ValueError("changed ranking splits or class counts")
    return dict(
        version=VERSION,
        sha256=sha,
        panel=review_rules.PANELS["A"],
        rows=rows,
        **{k: pool([r for r in rows if r["task"] == k]) for k in TASKS},
    )


def read(folder, sha):
    record = json.loads((folder / "roc.json").read_bytes())
    if record != summary(sha, record["rows"]):
        raise ValueError("unmatched ranking receipt")
    return record


def collect(root, points, *, complete):
    """Match supplemental ranks to the weights used in each point of the reference curve."""
    from . import curve

    output = []
    for p in points:
        folder = curve.location(root, p["stage"], p["stage_tables"])
        if not (folder / "roc.json").is_file():
            if complete:
                raise ValueError(f"missing ROC AUC at {p['tables']}")
            continue
        r = read(folder, p["snapshot_sha256"])
        output.append(
            dict(
                stage=p["stage"],
                tables=p["tables"],
                snapshot_sha256=r["sha256"],
                **{f"{task}_{field}": v for task in TASKS for field, v in r[task].items()},
            )
        )
    return output


def score(path, sha, scope, *, tables):
    if scope != "A":
        raise ValueError("use only the common 4096-label development curve")
    root = path.parent
    heads = dev_worker.restore(path, sha)
    splits = []
    scores, rows = measure(tables, heads, capture=splits)
    paired = root / "A.json"
    if paired.exists():
        base = json.loads(paired.read_bytes())
        review_rules.validate(base["scores"], "A")
        if base["sha256"] != sha or any(
            not math.isclose(
                value, base["scores"]["by_task"][task][key], rel_tol=1e-6, abs_tol=1e-7
            )
            for task, fields in scores["by_task"].items()
            for key, value in fields.items()
        ):
            raise ValueError("failed to reproduce the original development scores")
    stats = summary(sha, rows)
    if (root / "roc.json").exists():
        if read(root, sha) != stats:
            raise ValueError("different ranking on reviewed weights")
    else:
        on_track._commit(root / "roc.json", stats)
    if not (root / "split-scores.json").exists():
        on_track._commit(root / "split-scores.json", dict(sha256=sha, rows=splits))
    print(
        f"stage=roc snapshot={root.name} binary={stats['binary']['auc']:.6f} "
        f"multiclass={stats['multiclass']['auc']:.6f}",
        flush=True,
    )
    return dict(sha256=sha, scores=scores)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tables", type=Path, required=True)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("folders", type=Path, nargs="+")
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    for folder in a.folders:
        sha = json.loads((folder / "A.json").read_bytes())["sha256"]
        if (folder / "roc.json").exists():
            read(folder, sha)
        else:
            print(f"replaying={folder.name}", flush=True)
            score(folder / "init.pt", sha, "A", tables=a.tables)
