"""Reconstruct the loss coefficients for both task models from anonymous batch codes."""

import argparse
import csv
import hashlib
import io
import json
import re
from collections import Counter
from pathlib import Path

RECIPES = ("10000", "typed", "blend", "more", "pair", "search")
RUNS = tuple(f"{name}-{letter}" for name in RECIPES for letter in "ab")
NAMES = dict(G="New graphs", N="Native", H="History", T="Nine-wide", E="Equal-weight")


def terms(line):
    """Integer twelfths of a task model's loss for each of the four tables."""
    if not re.fullmatch(r"(?:[GNHTE][BMR]){4}", line):
        raise ValueError("expected four source and task pairs")
    regressions = line[1::2].count("R")
    return [
        (line[i : i + 2], 12 // (regressions if line[i + 1] == "R" else 4 - regressions))
        for i in range(0, 8, 2)
    ]


def tally(lines):
    views, coefficients = Counter(), Counter()
    updates = dict(classification=0, regression=0)
    for line in lines:
        items = terms(line)
        tasks = line[1::2]
        updates["regression"] += "R" in tasks
        updates["classification"] += tasks != "RRRR"
        for code, units in items:
            views[code] += 1
            coefficients[code] += units
    for name, count in updates.items():
        total = sum(v for k, v in coefficients.items() if (k[1] == "R") == (name == "regression"))
        if total != 12 * count:
            raise ValueError("coefficients did not sum to one per active predictor")
    return dict(views=dict(views), twelfths=dict(coefficients), updates=updates)


def same_tasks(codes):
    if len({code[1::2] for code in codes}) != 1:
        raise ValueError("different task at a matched position")


def audit(lines):
    if len(lines) != 10000:
        raise ValueError("expected 10,000 updates")
    views = [tally(lines[i : i + 2500])["views"] for i in range(0, 10000, 2500)]
    if not all(x == views[0] for x in views[1:]):
        raise ValueError("different source or task counts between passes")
    return tally(lines)


def analyze(raw, sha256):
    if hashlib.sha256(raw).hexdigest() != sha256:
        raise ValueError("batch code checksum mismatch")
    reader = csv.reader(io.StringIO(raw.decode("ascii")), strict=True)
    if next(reader, None) != ["step", *RUNS]:
        raise ValueError("unexpected set of runs")
    by_run = {name: [] for name in RUNS}
    for step, row in enumerate(reader, 1):
        if len(row) != 13 or row[0] != str(step):
            raise ValueError("missing or reordered update")
        for letter in range(2):
            # Skip the old control, which used different task frequencies.
            same_tasks(row[3 + letter :: 2])
        for name, code in zip(RUNS, row[1:], strict=True):
            by_run[name].append(code)
    records = {name: audit(lines) for name, lines in by_run.items()}
    for name, record in records.items():
        counts = record["views"]
        if name.startswith("10000-"):
            if any(k[0] == "G" for k in counts):
                raise ValueError("graph in the old control")
            continue
        if name.startswith("typed-") and any(k[0] != "G" for k in counts):
            raise ValueError("other source in the graph control")
        totals = [sum(n for key, n in counts.items() if key[1] == task) for task in "BMR"]
        if totals != [13336, 13332, 13332]:
            raise ValueError("different matched task totals")
    return dict(diagnostic_only=True, batch_codes_sha256=sha256, runs=records)


def percent(values, source, tasks):
    total = sum(n for k, n in values.items() if k[1] in tasks)
    return 100 * sum(n for k, n in values.items() if k[0] == source and k[1] in tasks) / total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("codes", type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--source", choices=tuple(NAMES), default="G")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = analyze(args.codes.read_bytes(), args.sha256)
    print(NAMES[args.source], "as a percentage of views and of each predictor's loss weights")
    print("Run            All   Binary    Multi  Regress   ClassWt   RegWt")
    for run, row in result["runs"].items():
        raw = [percent(row["views"], args.source, tasks) for tasks in ("BMR", "B", "M", "R")]
        mass = [percent(row["twelfths"], args.source, tasks) for tasks in ("BM", "R")]
        print(f"{run:<10}" + "".join(f"{n:9.3f}" for n in raw + mass))
    if args.out:
        with args.out.open("x", encoding="utf-8") as f:
            json.dump(result, f, sort_keys=True, separators=(",", ":"), allow_nan=False)
            f.write("\n")


if __name__ == "__main__":
    main()
