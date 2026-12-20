"""Audit small History transformations before and after the schema correction."""

import argparse
from pathlib import Path

import numpy as np
from graph_supply import graph, plan, routing

from . import accelerator, report


def inspect(r):
    # The operation and permutation draws only depend on the response seed,
    # row and column counts, context length, target type and random-stream order.
    # Replay with independent diagnostic columns. Never infer a permutation by
    # comparing two observed features, which may themselves be identical.
    job = plan.Job(r["slot"], "history", r["classes"], r["rows"], r["address"])
    n = job.rows
    w = r["width"]
    levels = plan.levels(job, width=w)
    rng = np.random.default_rng(42)
    x = rng.random((n, w), dtype=np.float32)
    y = (
        np.arange(n, dtype=np.int64) % job.classes
        if job.classes
        else rng.random(n, dtype=np.float32)
    )
    meta = {}
    routing.render(job, x, y, meta)
    if meta["operation"] != "permuted":
        return None
    moved = routing.levels(levels, meta)
    return dict(
        address=job.address,
        rows=n,
        width=w,
        order=meta["column_order"],
        observed_categorical=r["categories"],
        replayed_levels=levels,
        count_matches=sum(k > 0 for k in levels) == r["categories"],
        type_change=tuple(map(bool, moved)) != tuple(map(bool, levels)),
        vocabulary_change=moved != levels,
    )


def build(upstream, roots, out):
    graph.install(upstream)
    changes = []
    summary = []
    for root in roots:
        info, groups = accelerator.load(root)
        items = [
            r for r in groups["attempt"] if r["group"] == "history" and r["status"] == "accepted"
        ]
        candidates = [r for r in items if 2 <= r["width"] <= 4 and r["operation"] == "quantized"]
        records = [item for r in candidates if (item := inspect(r)) is not None]
        changes.extend(dict(phase=info["phase"], **r) for r in records)
        summary.append(
            dict(
                phase=info["phase"],
                history=len(items),
                possible=len(candidates),
                permutations=len(records),
                all_counts_match=all(r["count_matches"] for r in records),
                changed_types=sum(r["type_change"] for r in records),
                changed_vocabularies=sum(r["vocabulary_change"] for r in records),
                mixed_types=sum(0 < r["observed_categorical"] < r["width"] for r in records),
            )
        )
    out.mkdir(exist_ok=False, parents=True)
    report._write(out, "history-check", summary)
    if changes:
        report._write(out, "history-orders", changes)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--upstream", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("roots", nargs="+", type=Path)
    args = p.parse_args()
    build(args.upstream, args.roots, args.out)
