"""Export one error per development dataset and verify a stand-alone numerical replay."""

import csv
import io
import math

import course_replay
import numpy as np


def table(rows, reference, actual, names):
    if (
        len(rows) != 48
        or len(set(names)) != len(names)
        or set(names) - set(course_replay.NAMES)
        or "10000" not in names
    ):
        raise ValueError("incomplete or unknown development conditions")
    order = [(name, d) for name in course_replay.NAMES if name in names for d in "ab"]
    output = io.StringIO()
    writer = csv.writer(output, lineterminator="\n")
    fixed = ["number", "task", "constant", "tree", "released"]
    writer.writerow([*fixed, *(f"{name}_{letter}" for name, letter in order)])
    # Only the task and aggregate error values leave the per-query verifier.
    for i, (row, released) in enumerate(zip(rows, reference, strict=True)):
        if row["task"] not in course_replay.TASKS:
            raise ValueError("unexpected task")
        base = [row["simple"], row["boosted_tree"], released["error"]]
        values = base + [actual[name, letter, 10000][i]["error"] for name, letter in order]
        if any(not math.isfinite(v) or v < 0 for v in values):
            raise ValueError("unexpected measured loss")
        writer.writerow([i + 1, row["task"], *map(float, values)])
    return output.getvalue().encode("ascii")


def same(actual, expected):
    if np.shape(actual) != np.shape(expected) or not np.allclose(
        actual, expected, rtol=0, atol=1e-12
    ):
        raise ValueError("different independently computed score or interval")


def confirm(independent, report):
    decision = report["decision"]
    if (
        independent["ranking"] != decision["ranking"]
        or independent["choice"] != decision["carry_forward"]
        or independent["clear"] != decision["clear"]
        or independent["omit"] != decision["sensitivity"]["omit_one"]["carry_forward"]
        or independent["resample"] != decision["sensitivity"]["resample"]["carry_forward"]
    ):
        raise ValueError("different ranking, eligibility or sensitivity results")
    for name, score in independent["scores"].items():
        target = decision["scores"][name]
        same(score["mean"], target["macro"])
        same(score["seeds"], target["per_seed"])
        for task, value in score["tasks"].items():
            same(value, target["task"][task])
        if score["rejected"] != target["below_guard"]:
            raise ValueError("different task regressions")
    for name, value in independent["references"].items():
        same(value, report["references"][name]["gain"])
    for pair, comparison in zip(independent["comparisons"], decision["contrasts"], strict=True):
        if (
            pair["higher"] != comparison["higher"]
            or pair["lower"] != comparison["lower"]
            or pair["passed"] != comparison["positive"]
            or comparison["bonferroni"]["comparisons"] != 15
        ):
            raise ValueError("different comparisons")
        same(pair["mean"], comparison["gain"])
        same(pair["seeds"], comparison["per_seed"])
        same(pair["interval"], comparison["interval"])
        same(pair["simultaneous"], comparison["bonferroni"]["interval"])


def publish(rows, reference, actual, names, report, path):
    raw = table(rows, reference, actual, names)
    independent = course_replay.analyze(raw)
    confirm(independent, report)
    with path.open("xb") as f:
        f.write(raw)
    return independent["errors_sha256"]
