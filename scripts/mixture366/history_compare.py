"""Reconcile History with the paired screen, and cross all 16 inventories with all references."""

import argparse
import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean

import numpy as np
from confirm import digest
from dense import inventory
from direct_coverage import counts, matrix
from effective import write_csv
from history_extension import LOCK
from joint_validation import partition
from matched_widths import metrics, read
from paired_breadth import decisions
from paired_report import csv_rows
from portfolio import ledger
from robust_report import save

ROOT = Path(__file__).resolve().parents[2] / "docs/verification/issue366/search/strata"
PAIRED = ROOT / "paired-results"
POLICY = [48, 15, 12, 24, 0, 5]


def evaluate(job):
    o, w, j, out = job
    folder = o / f"history{j}"
    if not (folder / "done").exists() or read(folder / "choices.json") != dict(
        policies=dict(primary=POLICY), unavailable=[]
    ):
        raise ValueError("incomplete or changed History policy")
    source = folder / "primary-delivery.csv"
    book = csv_rows(source)
    raw = [r for group in inventory(o, w, j)[2:] for r in group]
    chosen = sorted((r for r in decisions(raw, book) if r["delivered"]), key=lambda r: r["address"])
    ids = [r["identity"] for r in book if r["delivered"] == "1"]
    if (
        len(raw) != 2400
        or len(set(ids)) != 1008
        or len(chosen) != 1008
        or Counter(r["task"] for r in chosen) != {"classification": 672, "regression": 336}
    ):
        raise ValueError("invalid inventory")
    stats = read(folder / "stats.json")["primary"]
    widths = [r["features"]["width"] for r in chosen]
    summary = dict(
        block=j,
        attempts=len(raw),
        accepted=stats["counts"]["accepted"],
        delivered=len(chosen),
        clf_pass=stats["counts"]["clf_pass"],
        weak=stats["counts"]["weak"],
        hard=stats["hard"],
        wide=sum(v > 64 for v in widths),
        over128=sum(v > 128 for v in widths),
        over256=sum(v > 256 for v in widths),
        maximum=max(widths),
    )
    if summary["wide"] != 48 or stats["shares"] != [504, 96, 408]:
        raise ValueError("changed reservations")
    pairs = []
    for seed in partition(j)[1]:
        files = [read(folder / f"{seed}{suffix}.json") for suffix in ("", "-real20", "-refined")]
        for key in ("native", "control"):
            expected = next(
                row for row in csv_rows(PAIRED / f"{key}-panels.csv") if int(row["seed"]) == seed
            )
            if any(float(expected[k]) != v for k, v in metrics(*files, key).items()):
                raise ValueError(f"unmatched control {j} {seed} {key}")
        pairs.append(dict(block=j, seed=seed, **metrics(*files, "primary")))
    checks = []
    for ref in csv_rows(PAIRED / "primary-direct.csv"):
        root = o / ("bank" + ref["block"]) / ref["seed"]
        anchor = root / "anchor.jsonl"
        if digest(anchor) != read(root / "receipt.json")["files"][anchor.name]:
            raise ValueError("changed anchor")
        t = ref["task"]
        n = int(ref["n"])
        h = counts(matrix(ledger(anchor), t), matrix(chosen, t), n)
        point = h[0] / n
        q = float(np.quantile(np.array(h) / n, 0.1))
        if int(ref["block"]) == j:
            original = read(folder / (ref["seed"] + ".json"))["primary"]
            if (
                original["after"][t]["n"] != n
                or abs(original["after"][t]["coverage"] - point) > 0.000000501
                or abs(original["sensitivity"][t]["q10"] - q) > 0.000000501
            ):
                raise ValueError("inconsistent paired support")
        checks.append(
            dict(
                seed=ref["seed"],
                task=t,
                n=n,
                primary=point,
                q10=q,
                passed=int(min(point, q) >= (0.85 if t == "classification" else 0.8)),
            )
        )
    if len({(r["seed"], r["task"]) for r in checks}) != 64:
        raise ValueError("incomplete cross")
    summary["cross_passes"] = 32 - len({r["seed"] for r in checks if not r["passed"]})
    write_csv(out / f"cross-{j}.csv", checks)
    record = dict(
        name="history",
        block=j,
        attempts=len(raw),
        delivered=len(ids),
        ledger=digest(source),
        ordered_ids=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
    )
    print(j, summary, flush=True)
    return pairs, summary, record, ids


def run(o, w, out, workers):
    if (
        digest(o / "history-lock.json") != LOCK
        or read(o / "history-lock.json")["primary"] != POLICY
    ):
        raise ValueError("wrong lock")
    out.mkdir()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(evaluate, [(o, w, j, out) for j in range(48, 64)]))
    rows = [r for block, *_ in results for r in block]
    if len({i for *_, ids in results for i in ids}) != 16128:
        raise ValueError("repeated History identity")
    write_csv(out / "panels.csv", rows)
    write_csv(out / "inventories.csv", [r[1] for r in results])
    write_csv(out / "ledgers.csv", [r[2] for r in results])
    summary = dict(
        name="history",
        panels=len(rows),
        coverage_passes=sum(
            min(r["clf"], r["clf_q10"]) >= 0.85 and min(r["reg"], r["reg_q10"]) >= 0.80
            for r in rows
        ),
    )
    for k in rows[0]:
        if k not in ("block", "seed"):
            reduce = min if k in ("clf", "clf_q10", "reg", "reg_q10") else mean
            summary[k] = round(reduce(r[k] for r in rows), 7)
    write_csv(
        out / "summary.csv",
        [r for r in csv_rows(PAIRED / "summary.csv") if r["name"] in ("primary", "nine")]
        + [summary],
    )
    decision = next(
        r for r in csv_rows(ROOT / "confirmation/decisions.csv") if r["name"] == "history"
    )
    arm = dict(
        tag="history", policy=POLICY, decision=decision, identities=16128, status="EXPLORATORY_ONLY"
    )
    save(out / "arms.json", dict(arms=dict(history=arm), ledgers=digest(out / "ledgers.csv")))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("o", "w", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--workers", type=int, default=4)
    run(**vars(p.parse_args()))
