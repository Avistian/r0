"""Cross-check two supply diagnostics against all previously used extension panels."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from direct_coverage import counts, matrix
from effective import write_csv
from measure import descriptors, scores
from portfolio import ledger
from prepare_public import rank
from verify_split_profile import sha

from r0.modules.generation import TrainingMixture

ROOT = (
    Path(__file__).resolve().parents[2] / "docs/verification/issue366/search/strata/paired-results"
)
PINS = {
    64: "4a7aaf274f92aaae8f00e5fba7958a504708a6166b553bb9bab5598a035e9bb8",
    65: "b276a4a9c42a15436186ae384498582edbf57b735986af5544f845e16111e018",
}


def probe(draw):
    t = draw.table
    return dict(
        address=draw.address,
        task="classification" if t.classification else "regression",
        accepted=t.accepted,
        features=descriptors(t.x, t.context),
        gbdt=scores(t.x, t.y, t.context, t.classification)["gbdt"],
    )


def audit(o, raw, library, out, workers):
    out.mkdir()
    plan = TrainingMixture("revised-split", core="official", feasible_wide=True)
    with (ROOT / "primary-direct.csv").open() as stream:
        panels = list(csv.DictReader(stream))
    if len({(r["seed"], r["task"]) for r in panels}) != 64:
        raise ValueError("incomplete panels")
    summaries = []
    for block, pin in PINS.items():
        inventory = rank(plan, raw, library, block, workers)
        ids = set(inventory.delivered_addresses)
        path = out / f"{block}.csv"
        write_csv(
            path,
            [
                dict(
                    address=d.address,
                    identity=d.table.identity,
                    accepted=int(d.table.accepted),
                    delivered=int(d.address in ids),
                )
                for d in inventory.draws
            ],
        )
        if sha(path) != pin:
            raise ValueError("different proposal or selection")
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(probe, inventory.draws, chunksize=8))
        chosen = sorted((r for r in rows if r["address"] in ids), key=lambda r: r["address"])
        clf = [r for r in rows if r["task"] == "classification"]
        report = []
        for ref in panels:
            task = ref["task"]
            n = int(ref["n"])
            root = o / ("bank" + ref["block"]) / ref["seed"]
            anchor = root / "anchor.jsonl"
            if sha(anchor) != json.loads((root / "receipt.json").read_text())["files"][anchor.name]:
                raise ValueError("changed reference")
            hits = counts(matrix(ledger(anchor), task), matrix(chosen, task), n)
            floor = 0.85 if task == "classification" else 0.80
            primary = hits[0] / n
            q10 = float(np.quantile(np.array(hits) / n, 0.1))
            report.append(
                dict(
                    seed=ref["seed"],
                    task=task,
                    n=n,
                    primary=primary,
                    q10=q10,
                    passed=int(min(primary, q10) >= floor),
                )
            )
        write_csv(out / f"support-{block}.csv", report)
        summaries.append(
            dict(
                block=block,
                classification=len(clf),
                accepted_classification=sum(r["accepted"] for r in clf),
                weak=sum(r["gbdt"] < 0.02 for r in clf),
                hard_regression=sum(r["gbdt"] < 0.15 and r["task"] == "regression" for r in chosen),
                passed=sum(
                    all(r["passed"] for r in report if r["seed"] == seed)
                    for seed in {r["seed"] for r in report}
                ),
            )
        )
        print(summaries[-1], flush=True)
    write_csv(out / "quality.csv", summaries)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("o", "raw", "library", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--workers", type=int, default=2)
    audit(**vars(p.parse_args()))
