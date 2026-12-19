"""Reproduce the paired coverage comparison from anonymous per-request counts."""

import argparse
import csv
import hashlib
import io
import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
from level_coverage import COUNTS
from mixture367 import coverage_policy, level_policy

MODES = {"reference": coverage_policy.request, "expanded": level_policy.request}
TASKS = ("binary", "multiclass", "regression")
DESIGN = ("index", "task", "changed", "band", "planned", "attempts", "accepted", "seconds")


def read(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"unverified {path.name}")
    return data.decode("ascii")


def check(row, mode, i):
    expected = MODES[mode](i, 0)
    proposed = sum(k > 32 for k in expected.levels)
    changed = int(coverage_policy.request(i, 0) != level_policy.request(i, 0))
    fields = (i, expected.task, changed, expected.band, proposed)
    if row[:5] != list(map(str, fields)) or len(row) != len(DESIGN) + len(COUNTS):
        raise ValueError("unmatched design")
    retries, outcome, duration = int(row[5]), int(row[6]), float(row[7])
    if (
        not 1 <= retries <= 32
        or outcome not in (0, 1)
        or not math.isfinite(duration)
        or duration < 0
    ):
        raise ValueError("invalid generation outcome")
    values = row[len(DESIGN) :]
    if not outcome:
        if retries != 32 or any(values):
            raise ValueError("partial or populated exhausted position")
        return None
    d = dict(zip(COUNTS, map(int, values), strict=True))
    cells = d["query_cells"]
    if (
        min(d.values()) < 0
        or d["tables"] != 4
        or d["categorical_tables"] != 4 * bool(expected.quarters)
        or d["categorical_features"] > 4 * sum(k > 0 for k in expected.levels)
        or d["tables_over_capacity"] > d["categorical_tables"]
        or not d["tables_over_capacity"] <= d["columns_over_capacity"] <= proposed * 4
        or cells != 256 * d["categorical_features"]
        or cells != sum(d[key] for key in ("missing", "pooled", "unknown", "retained"))
        or not d["pooled_256"] <= d["pooled_128"] <= d["pooled_64"] <= d["pooled"]
        or d["queries_pooled"] > d["pooled"]
        or d["queries_unknown"] > d["unknown"]
    ):
        raise ValueError("inconsistent table, category or cell counts")
    p, n = d["queries_pooled"], d["queries_unknown"]
    if not max(p, n) <= d["queries_affected"] <= min(1024, p + n):
        raise ValueError("inconsistent question union")
    return d


def records(folder, label, info):
    raw = read(folder / (label + ".csv"), info["file"])
    stream = csv.reader(io.StringIO(raw))
    if next(stream, None) != [*DESIGN, *COUNTS]:
        raise ValueError("changed columns")
    data = {}
    totals = Counter()
    failures = info["rejected"]
    for i, row in zip(level_policy.PILOT, stream, strict=True):
        counts = check(row, label, i)
        totals.update(attempts=int(row[5]), accepted=int(row[6]), seconds=float(row[7]))
        if counts:
            totals.update(counts)
            totals.update(with_large_vocabulary=int(counts["tables_over_capacity"] > 0))
        data[i] = row, counts
    if (
        "accepted" in failures
        or any(type(n) is not int or n < 1 for n in failures.values())
        or totals["attempts"] - totals["accepted"] != sum(failures.values())
    ):
        raise ValueError("unmatched refusals")
    return data, dict(counts=totals, refusals=failures)


def primary(groups):
    rng = np.random.default_rng(36709)
    draws = np.zeros(10000)
    task = {}
    for name in TASKS:
        matched = np.array(groups[name], dtype=float)
        if not len(matched):
            raise ValueError("missing a paired task")
        delta = (matched[:, 1] - matched[:, 0]) / 1024
        draws += rng.choice(delta, size=(10000, len(delta))).mean(1) / 3
        task[name] = dict(
            pairs=len(delta),
            reference=float(matched[:, 0].mean() / 1024),
            expanded=float(matched[:, 1].mean() / 1024),
            difference=float(delta.mean()),
        )
    return dict(
        task=task,
        pairs=sum(r["pairs"] for r in task.values()),
        interval95=np.quantile(draws, [0.025, 0.975]).tolist(),
        **{k: float(np.mean([r[k] for r in task.values()])) for k in (*MODES, "difference")},
    )


def analyze(folder, digest):
    receipt = json.loads(read(folder / "manifest.json", digest))
    if (
        receipt["smoke"] is not False
        or set(receipt["modes"]) != set(MODES)
        or not re.fullmatch("[a-f0-9]{64}", receipt["log"])
    ):
        raise ValueError("expected the complete pilot")
    inputs = {}
    report = {}
    for label in MODES:
        inputs[label], report[label] = records(folder, label, receipt["modes"][label])
    groups = {name: [] for name in TASKS}
    repeats = 0
    for i in level_policy.PILOT:
        (a, left), (b, right) = [inputs[k][i] for k in MODES]
        if a[2] == "0":
            if a[:7] != b[:7] or left != right:
                raise ValueError("changed repeat control")
            repeats += 1
        if left is not None and right is not None:
            groups[a[1]].append([left["queries_affected"], right["queries_affected"]])
    return dict(primary=primary(groups), repeats=repeats, all_positions=report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--digest", required=True)
    args = parser.parse_args()
    print(json.dumps(analyze(args.folder, args.digest), sort_keys=True, allow_nan=False, indent=2))
