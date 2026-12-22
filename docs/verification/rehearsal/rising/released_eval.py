"""Replay the released single-view predictor's exact development queries locally.

Never join these numbers to the 128-query monitoring series. Only the two
million-table endpoints can enter this comparison. No changes to training.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from compare_reference import IDENTITY, estimate, official
from encoding_study import breakdown, skill
from graph_supply import dev_panel, dev_worker, on_track
from mixture367 import tabicl_queries as queries
from official_reference import dataset as released_dataset
from panel_study import development
from reference_export import COUNTS, metadata
from rehearsal.curve import location
from released_view import NAMES, OFFICIAL, TASKS, TREE

from r0.modules import comparison


def match(frozen, other):
    if any(frozen[k] != other[k] for k in IDENTITY):
        raise ValueError("different source, split, class or query order")


def difference(rows, left, right):
    x, y = np.asarray(left), np.asarray(right)
    if x.shape != y.shape or x.shape != (len(rows),) or not np.isfinite([x, y]).all():
        raise ValueError("unmatched or invalid skill")
    d = x - y
    interval = estimate(rows, d[None, :], by_task=True)
    return dict(
        gain=interval["gain"],
        interval=interval["interval"],
        tasks={t: v[0] for t, v in interval["task"].items()},
        task_intervals=interval["task_intervals"],
        better=int((d > 0).sum()),
        tied=int((d == 0).sum()),
        worse=int((d < 0).sum()),
    )


def ranks(rows, values):
    """Count sole first places separately from ties, retaining only aggregate numbers."""
    if (
        len({r["did"] for r in rows}) != len(rows)
        or {r["task"] for r in rows} != set(TASKS)
        or any(type(r["queries"]) is not int or r["queries"] < 1 for r in rows)
    ):
        raise ValueError("invalid ranking panel")
    if set(values) != set(NAMES) or any(np.shape(v) != (len(rows),) for v in values.values()):
        raise ValueError("incomplete skill grid")
    matrix = np.stack([values[k] for k in NAMES])
    if not np.isfinite(matrix).all() or np.any(np.abs(matrix) > 1):
        raise ValueError("invalid skill values")
    best = matrix == matrix.max(axis=0)
    sole = best.sum(axis=0) == 1

    def tally(indices):
        return dict(
            tables=len(indices),
            queries=sum(rows[i]["queries"] for i in indices),
            ties=int((~sole[indices]).sum()),
            wins={
                k: int((sole[indices] & mask[indices]).sum())
                for k, mask in zip(NAMES, best, strict=True)
            },
        )

    tasks = {t: tally([i for i, r in enumerate(rows) if r["task"] == t]) for t in TASKS}
    return dict(**tally(list(range(len(rows)))), task=tasks)


def predict(root, arm, summary, tables, out):
    meta = metadata(arm, summary)
    dev_panel.sources(tables)
    path = location(root, "C", COUNTS[arm][-1]) / "init.pt"
    heads = dev_worker.restore(path, meta["snapshot"])
    states = {name: heads[k].state_dict() for k, name in on_track.HEADS.items()}
    if on_track.fingerprint(states) != meta["weights"]:
        raise ValueError("different evaluated tensors")
    specs = [s for _, s in dev_panel.descriptors("A")]
    result = queries.measure_panel(
        specs, tables, lambda view: heads[bool(view.classes)](view), meta, out
    )
    with out.with_suffix(".receipt.json").open("x") as f:
        json.dump(dict(model=meta, **result), f, allow_nan=False)


def predictions(path, meta):
    receipt = json.loads(path.with_suffix(".receipt.json").read_bytes())
    if receipt["model"] != meta or receipt["diagnostic_only"] is not True:
        raise ValueError("wrong endpoint or protocol")
    return receipt["rows"], queries.read(path, meta, receipt["private_sha256"])


def report(tables, tree, released, files):
    if (
        on_track.file_digest(tree) != TREE
        or on_track.file_digest(released / "reference.json") != OFFICIAL
    ):
        raise ValueError("need the exact archived controls and released predictor")
    base = json.loads(tree.read_bytes())
    controls = base["rows"]
    ref, records, _ = official(released, base)
    dev_panel.sources(tables)
    evidence = {arm: predictions(path, meta) for arm, (path, meta) in files.items()}
    if set(files) != set(COUNTS) or any(
        len(rows) != len(data) or len(data) != 48 for rows, data in evidence.values()
    ):
        raise ValueError("incomplete endpoint evidence")
    for pos, ((_, spec), row, stored) in enumerate(
        zip(dev_panel.descriptors("A"), ref, records, strict=True)
    ):
        table = comparison.arena_table(tables, spec)
        if released_dataset(table, None, stored)[0] != row:
            raise ValueError("different released prediction scores")
        for rows, data in evidence.values():
            match(stored, data[pos])
            if queries.dataset(table, None, saved=data[pos])[0] != rows[pos]:
                raise ValueError("different endpoint scores")
    if len(ref) != 48 or sum(r["queries"] for r in ref) != 40837:
        raise ValueError("incomplete reference queries")
    groups = dict(tree=[dict(c, error=c["boosted_tree"]) for c in controls], released=ref)
    groups.update({arm: rows for arm, (rows, _) in evidence.items()})
    scores = {
        name: (development if name == "tree" else breakdown)(rows, controls)
        for name, rows in groups.items()
    }
    values = {name: skill(rows, "dev", controls) for name, rows in groups.items()}
    effects = {
        a + "_minus_" + b: difference(ref, values[a], values[b])
        for i, a in enumerate(groups)
        for b in list(groups)[:i]
    }
    return dict(
        split="development",
        diagnostic_only=True,
        queries=40837,
        sources=dict(tree=TREE, released=OFFICIAL),
        models={arm: meta for arm, (_, meta) in files.items()},
        scores=scores,
        ranks=ranks(ref, values),
        comparisons=effects,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    measure = sub.add_parser("predict")
    measure.add_argument("--arm", choices=COUNTS, required=True)
    measure.add_argument("--threads", type=int, choices=range(1, 13), default=2)
    replay = sub.add_parser("report")
    for p, fields in (
        (measure, "root summary"),
        (replay, "tree released control rising left right"),
    ):
        for name in (fields + " tables out").split():
            p.add_argument("--" + name, type=Path, required=True)
    a = parser.parse_args()
    if a.action == "predict":
        torch.set_num_threads(a.threads)
        predict(a.root, a.arm, a.summary, a.tables, a.out)
    else:
        torch.set_num_threads(1)
        files = dict(
            control=(a.control, metadata("control", a.left)),
            rising=(a.rising, metadata("rising", a.right)),
        )
        result = report(a.tables, a.tree, a.released, files)
        with a.out.open("x") as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write("\n")


if __name__ == "__main__":
    main()
