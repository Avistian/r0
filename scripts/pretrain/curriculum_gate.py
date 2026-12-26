"""Reproduce the CPU comparison before authorizing a bounded synthetic policy.

The paired test measures enrichment of learnable weaknesses. It cannot establish
a validation gain after training. No development data enters these checks.
"""

import json
import math

from graph_supply import adaptive, adaptive_draws, on_track

from . import calibrate, challenges, curriculum_fit


def decide(report):
    """At 7.5% nominations, two-thirds qualifying gives the requested 5%."""
    n = report["matches"]
    old, new = report["control"], report["selected"]
    flags = []
    if (
        n < 1800
        or n + report["exhausted"] < 2000
        or n < 19 * report["exhausted"]
        or report["priority"] + report["limit"] != n
        or not 2 * n <= 3 * report["priority"] <= 3 * n
    ):
        flags.append("insufficient coverage")
    if not (
        0 < report["gap_gain_low"] <= report["gap_gain"] <= report["gap_gain_high"] <= adaptive.CAP
        and new["witness_rate"] > old["witness_rate"]
    ):
        flags.append("learnable gap unconfirmed")
    if not (new["signal_rate"] >= old["signal_rate"] and new["solved_rate"] <= old["solved_rate"]):
        flags.append("weaker or saturated problems")
    return flags


def decision(trial, row, models):
    if row["outcome"] == "exhausted":
        return
    index = row["index"]
    last = row["attempts"] - 1
    count = row["redraws"]
    seen = {challenges.address(trial, index, i): i for i in range(last + 1)}
    first = seen.get(row["original"])
    control = row["control"]["descriptors"]
    selected = row["selected"]["descriptors"]
    if (
        first is None
        or row["address"] != challenges.address(trial, index, last)
        or type(count) is not int
        or not 0 <= count <= min(last - first, adaptive_draws.MAX_REDRAWS)
        or (count == 0) != (first == last)
        or any(vector[9] != row["role"][3] for vector in (control, selected))
        or (count == 0 and row["selected"] != row["control"])
        or (count and adaptive.priority(models, control))
        or row["outcome"] not in ("priority", "limit")
        or adaptive_draws.decide(models, selected, count) != row["outcome"]
        or not all(math.isfinite(x) for x in control)
    ):
        raise ValueError("unverified matched curriculum decision")


def qualify(packet, directory, paired, snapshot):
    """Bind the fit and independent trial to verified weights and the next window."""

    def read(path):
        return json.loads(path.read_bytes())

    record = read(snapshot / "record.json")
    result = read(paired / "paired.json")
    trial, count = result["trial"], result["count"]
    metadata = calibrate.meta(
        packet["stage"],
        packet["first"],
        record["through"],
        record["checkpoint"],
        record["sha256"],
        trial,
        count,
    )
    scores = paired / "rows.jsonl"
    if (
        record["approved"] is not True
        or not 2000 <= count <= 4096
        or on_track.file_digest(snapshot / "observation.pt") != record["sha256"]
        or result["fit_sha256"] != on_track.file_digest(directory / "fit.json")
        or result["rows_sha256"] != on_track.file_digest(scores)
        or any(result[k] != v for k, v in metadata.items())
    ):
        raise ValueError("different synthetic evidence")
    models = calibrate.read_fit(directory, metadata)
    tasks = challenges.tasks(packet["stage"], packet["first"], trial, count)
    rows = [json.loads(line) for line in scores.read_text().splitlines()]
    calibrate.verify(tasks, rows)
    for row in rows:
        decision(trial, row, models)
    report = curriculum_fit.compare(rows)
    if report != result["report"]:
        raise ValueError("different matched measurements")
    issues = decide(report)
    if issues:
        raise ValueError(f"unqualified curriculum: {issues}")
    return adaptive.policy(
        packet,
        models,
        record["through"],
        record["checkpoint"],
        on_track.file_digest(paired / "paired.json"),
    )
