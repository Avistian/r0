"""Cross each frozen inventory with every extension reference. No policy selection."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from direct_coverage import counts, matrix, read, selection
from effective import write_csv
from paired_report import csv_rows
from portfolio import ledger
from verify_split_profile import sha

ROOT = (
    Path(__file__).resolve().parents[2] / "docs/verification/issue366/search/strata/paired-results"
)


def evaluate(job):
    o, j = job
    results = []
    for arm in ("primary", "nine"):
        selected = selection(o, j, o / f"paired{j}", arm)
        rows = csv_rows(ROOT / f"{arm}-direct.csv")
        if len(rows) != 64 or len({(r["seed"], r["task"]) for r in rows}) != 64:
            raise ValueError("incomplete reference list")
        for r in rows:
            task = r["task"]
            n = int(r["n"])
            root = o / ("bank" + r["block"]) / r["seed"]
            anchor = root / "anchor.jsonl"
            if sha(anchor) != read(root / "receipt.json")["files"][anchor.name]:
                raise ValueError("changed reference")
            hits = counts(matrix(ledger(anchor), task), matrix(selected, task), n)
            if int(r["block"]) == j and hits != list(map(int, r["hits"].split())):
                raise ValueError("disagreement with paired recount")
            results.append(
                dict(
                    arm=arm,
                    inventory=j,
                    reference=int(r["block"]),
                    seed=int(r["seed"]),
                    task=task,
                    n=n,
                    primary=hits[0] / n,
                    q10=float(np.quantile(np.array(hits) / n, 0.1)),
                )
            )
    return results


def run(o, out, workers):
    out.mkdir()
    summary = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for rows in pool.map(evaluate, [(o, j) for j in range(48, 64)]):
            j = rows[0]["inventory"]
            write_csv(out / f"block-{j}.csv", rows)
            for name in ("primary", "nine"):
                arm = [r for r in rows if r["arm"] == name]
                failed = {
                    r["seed"]
                    for r in arm
                    if min(r["primary"], r["q10"])
                    < (0.85 if r["task"] == "classification" else 0.8)
                }
                summary.append(
                    dict(
                        inventory=j,
                        arm=name,
                        passes=32 - len(failed),
                        failed=" ".join(map(str, sorted(failed))),
                        **{
                            f"{task}_{field}": min(r[field] for r in arm if r["task"] == task)
                            for task in ("classification", "regression")
                            for field in ("primary", "q10")
                        },
                    )
                )
            print(j, flush=True)
    write_csv(out / "summary.csv", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("o", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=2)
    run(**vars(p.parse_args()))
