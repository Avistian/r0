"""Audit disjoint draws against a single unoptimized traversal of 16,384 rows."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from graph_supply import forest, graph, parity, plan, reference
from graph_supply.measure import isolate

from r0.modules.generation import mixture_gate


def addresses(path, per_cell):
    groups = {(part, fraction): [] for part in ("rare", "other") for fraction in range(4)}
    with path.open() as f:
        for record in map(json.loads, f):
            if record["section"] != "transfer-flex4":
                continue
            row = record["event"]
            if row["section"] == "attempt" and row["status"] == "accepted" and "selected" in row:
                address = row["address"]
                groups[row["selected"], address % 4].append(address)
    if any(len(ids) < per_cell for ids in groups.values()):
        raise ValueError("insufficient stratified addresses")
    return [seed for ids in groups.values() for seed in sorted(ids)[:per_cell]]


def paired(address):
    job = plan.Job(0, "typed", 2, 4096, address)
    q = graph.Request(address, 4096, plan.levels(job), 2)
    x, y = reference.original(replace(q, rows=16384))
    comparisons = []
    with graph.fitted(q) as emit:
        for i in range(4):
            candidate = emit()
            sl = slice(4096 * i, 4096 * (i + 1))
            old = parity._oob(q, x[sl], y[sl], mixture_gate)[1]
            new = parity._oob(q, candidate.x, candidate.y, forest.gate)[1]
            comparisons.append(
                parity.compare(
                    x[sl], y[sl], candidate.x, candidate.y, 2, old == "accepted", new == "accepted"
                )
            )
    if any(np.array_equal(x[:4096], x[i : i + 4096]) for i in range(4096, 16384, 4096)):
        raise ValueError("repeated emission")
    return dict(pairs=comparisons, passed=all(pair["passed"] for pair in comparisons))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--receipts", type=Path, required=True)
    parser.add_argument("--per-cell", type=int, default=5)
    parser.add_argument("--memory", type=int, default=2500)
    args = parser.parse_args()
    graph.install(args.upstream)
    cases = addresses(args.receipts, args.per_cell)
    for identifier, result in isolate(paired, cases, memory=args.memory, timeout=900):
        print(json.dumps(dict(address=identifier, **result), allow_nan=False), flush=True)
