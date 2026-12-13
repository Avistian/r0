"""Apply the frozen decision separately to regular and adaptive-width deliveries."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from allocation_decision import gates
from balance_audit import NAMES, OFFSETS, PAIRS, START, packet
from breadth_audit import TASKS, load_test
from confirm import digest
from core_share import role
from portfolio import ledger
from report import summary
from robust_report import save


def evaluate(counts, reports, shares):
    if (
        len(counts) != 2
        or len(reports) != 4
        or len(shares) != 2
        or any(sum(s) != 1008 for s in shares)
    ):
        raise ValueError("incomplete confirmation")
    result = gates(counts, reports)
    result["shares"] = shares
    result["eligible"] = result["pass"] and all(n >= 504 and o >= 404 for n, _, o in shares)
    result["min_behavior"] = min(r["sensitivity"][t]["behavior"] for r in reports for t in TASKS)
    result["margin"] = min(
        min(result[t]["primary"], result[t]["lower"]) - cut
        for t, cut in zip(TASKS, (0.85, 0.80), strict=True)
    )
    return result


def winner(results, tag):
    keys = [key for key, v in results.items() if key.startswith(tag + "-") and v["eligible"]]
    return max(
        keys, key=lambda key: (results[key]["margin"], results[key]["min_behavior"]), default="HOLD"
    )


def deliveries(out):
    frozen = packet(out)
    root = out / "validation"
    wide = list(ledger(root / "aux/probe.jsonl"))
    if [r["address"] for r in wide] != list(range(START, START + 240)):
        raise ValueError("unexpected auxiliary bank")
    for r in wide:
        r["operation"] = (
            "native" if r["family"] == "graph-augmented" and r["task"] == "regression" else "curved"
        )
    for idx, pair in enumerate(PAIRS):
        panels, raw = load_test(root, pair, frozen["plans"], offsets=OFFSETS)
        folder = out / str(pair[0])
        inv = {}
        extra = wide[idx * 120 : (idx + 1) * 120]
        removed = set(
            np.random.default_rng(frozen["removed_block_seeds"][idx]).permutation(200)[:10]
        )
        short = [r for i, r in enumerate(raw["breadth"]) if i // 12 not in removed]
        stats = json.loads((folder / "stats.json").read_bytes())
        for tag in ("regular", "width"):
            rows = {r["address"]: r for r in (short + extra if tag == "width" else raw["breadth"])}
            for name in NAMES:
                key = tag + "-" + name
                with (folder / f"{key}-delivery.csv").open() as stream:
                    records = list(csv.DictReader(stream))
                if [int(r["address"]) for r in records] != list(rows) or len(records) != 2400:
                    raise ValueError("invalid delivery ledger")
                chosen = []
                for r in records:
                    row = rows[int(r["address"])]
                    if (
                        r["identity"] != row["identity"]
                        or int(r["accepted"]) != row["accepted"]
                        or r["delivered"] not in ("0", "1")
                        or int(r["delivered"]) > int(r["accepted"])
                    ):
                        raise ValueError("unmatched delivery")
                    if int(r["delivered"]):
                        chosen.append(row)
                recomputed = summary(
                    [
                        dict(row, delivered=bool(int(r["delivered"])))
                        for row, r in zip(rows.values(), records, strict=True)
                    ]
                )
                if recomputed != stats[key]["counts"]:
                    raise ValueError("unmatched raw statistics")
                inv[key] = sorted(chosen, key=lambda r: r["address"])
        yield pair, panels, inv


def run(out):
    stats = []
    reports = []
    opened = []
    shares = []
    for pair, _, inv in deliveries(out):
        folder = out / str(pair[0])
        stats.append(json.loads((folder / "stats.json").read_bytes()))
        shares.append(
            {k: [sum(role(r) == i for r in rows) for i in range(3)] for k, rows in inv.items()}
        )
        for seed in pair:
            reports.append(json.loads((folder / f"{seed}.json").read_bytes()))
            opened.append(json.loads((folder / f"{seed}-open.json").read_bytes()))
    results = {
        k: evaluate(
            [s[k]["counts"] for s in stats], [r[k] for r in reports], [s[k] for s in shares]
        )
        for k in stats[0]
    }
    selection = {tag: winner(results, tag) for tag in ("regular", "width")}
    for k, res in results.items():
        res["external"] = {
            field: round(sum(o[k][field] for o in opened) / 4, 6) for field in opened[0][k]
        }
    files = {
        str(f.relative_to(out)): digest(f)
        for pair in PAIRS
        for f in sorted((out / str(pair[0])).glob("*"))
        if f.is_file()
    }
    save(
        out / "decision.json",
        dict(
            selection=selection,
            results=results,
            files=files,
            frozen=digest(out / "validation/frozen.json"),
            production="HOLD",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    run(p.parse_args().out)
