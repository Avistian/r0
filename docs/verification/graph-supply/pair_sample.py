"""Pair the two support audits by planned position and the archived #367 identity."""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from rebuild_sample import FIRST, PLANS, STOP
from scan_sample import write_csv


def read(folder, arm):
    with (folder / "sample-receipt.csv").open() as f:
        (receipt,) = csv.DictReader(f)
    data = (folder / "signal.jsonl").read_bytes()
    if (
        receipt["variant"] != arm
        or receipt["plan"] != PLANS[arm]
        or receipt["results"] != hashlib.sha256(data).hexdigest()
        or int(receipt["supports"]) != STOP - FIRST
        or int(receipt["verified"]) != 40000
        or int(receipt["batches"]) != 305
    ):
        raise ValueError(f"{arm} sample has no matching receipt")
    records = list(map(json.loads, data.splitlines()))
    rows = {r["slot"]: r for r in records}
    ids = {r["archived_id"] for r in records}
    if set(rows) != set(range(FIRST, STOP)) or len(rows) != len(records) or len(ids) != len(rows):
        raise ValueError(f"{arm} missing or duplicate matches")
    return rows


def flags(row):
    x = row["fresh"]
    panel = row["blind"]
    return dict(
        useful=x["both_useful"],
        hard=x["both_hard"],
        simple=x["simple"],
        two_level=x["two_level"],
        imbalanced=x["imbalanced"],
        missing=x["missing"],
        typed=x["categorical"] > 0,
        confirmed=panel["confirmed"] >= 3,
        any_confirmation=panel["confirmed"] > 0,
        shuffled=panel["null"] > 0,
    )


def pairs(before, after):
    fixed = (
        "slot",
        "classes",
        "arm",
        "rows",
        "support",
        "archived_id",
        "matched",
        "saved",
        "archived",
    )
    receipt = ("address", "origin", "part")
    counters = defaultdict(Counter)
    changes = defaultdict(Counter)
    keys = None
    if before.keys() != after.keys():
        raise ValueError("unmatched planned positions")
    for slot, old in before.items():
        new = after[slot]
        for field in fixed:
            if old[field] != new[field]:
                raise ValueError(f"unmatched {field} at {slot}")
        if old["fresh"]["columns"] != new["fresh"]["columns"]:
            raise ValueError(f"width changed at {slot}")
        k = old["classes"]
        task = "binary" if k == 2 else "multiclass" if k else "regression"
        a, b = flags(old), flags(new)
        if b["simple"] or b["two_level"]:
            raise ValueError(f"retained an excluded shortcut at {slot}")
        keys = tuple(a)
        same = all(old[f] == new[f] for f in receipt)
        for group in ("all", task, old["arm"]):
            counters[group].update(
                dict(
                    tables=1,
                    same_draw=same,
                    matching_scores=old["fresh"] == new["fresh"],
                    matching_challenge=old["blind"] == new["blind"],
                    different_scores_same_draw=same and old["fresh"] != new["fresh"],
                )
            )
            for field in keys:
                if not (a[field] in (True, False) and b[field] in (True, False)):
                    raise ValueError(f"nonbinary flag {field}")
                changes[group, field][int(a[field]), int(b[field])] += 1
    if not keys:
        raise ValueError("empty sample")
    movement = []
    matches = []
    for group in sorted(counters):
        matches.append(dict(group=group, **counters[group]))
        for field in keys:
            t = changes[group, field]
            movement.append(
                dict(
                    group=group,
                    stat=field,
                    tables=sum(t.values()),
                    neither=t[0, 0],
                    gained=t[0, 1],
                    lost=t[1, 0],
                    both=t[1, 1],
                    control=t[1, 0] + t[1, 1],
                    screened=t[0, 1] + t[1, 1],
                )
            )
    return matches, movement


def run(control, screened, out):
    summary, movements = pairs(read(control, "control"), read(screened, "screened"))
    out.mkdir(exist_ok=False)
    write_csv(out, "sample-overlap", summary)
    write_csv(out, "sample-movements", movements)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("control", "screened", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    run(**vars(parser.parse_args()))
