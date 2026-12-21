"""Only aggregate development receipts cross the monitoring boundary."""

import hashlib
import json
import math
from statistics import fmean

EVERY = 5000
TASKS = ("binary", "multiclass", "regression")
CAPS = {"fast": 2048, "A": 4096, "B": 10000, "C": 60000}
SPLITS = (0, 1)
QUERIES = 128
VERSION = "arena-monitor-35-v1"
# Hash of (version, scope, ordered dataset numbers, split IDs and split digests).
PANELS = {
    "fast": "52c502c7041283e6b661db3758afc0502adfad4934be131a8abe93cd183e1872",
    "A": "d31840e39c486cc91a005547f24cb507e99c6c55c855173266ace3e3c063ce6b",
    "B": "40c5f6eb3a443e182a00f684998b30c59665c7eb3f3385cdb2777a429e4b4a19",
    "C": "3e1ef27adeaaef9397145785e7a4e2bf138a3d10c316dd0fc50278ba79cc9abe",
}
AT_CAP = {"fast": (2, 2, 2), "A": (20, 2, 7), "B": (14, 1, 6), "C": (4, 1, 0)}


def digest(value):
    return hashlib.sha256(
        json.dumps(value, separators=(",", ":"), allow_nan=False, sort_keys=True).encode()
    ).hexdigest()


def validate(result, scope):
    """Check all declared task metrics, panel identity, coverage and loss reduction."""
    if scope not in CAPS:
        raise ValueError("unapproved monitoring scope")
    expected = dict(
        version=VERSION,
        scope=scope,
        panel=PANELS[scope],
        datasets=9 if scope == "fast" else 48,
        splits=len(SPLITS),
        queries=QUERIES,
        context_cap=CAPS[scope],
        min_context=620,
        full_length={task: k for task, k in zip(TASKS, AT_CAP[scope], strict=True) if k},
    )
    fields = {"by_task", "loss", "full_length_relative_loss", "seconds"}
    if scope != "fast":
        fields.add("short_length_relative_loss")
    if set(result) != set(expected) | fields:
        raise ValueError("unexpected development panel fields")
    if any(result.get(key) != value for key, value in expected.items()):
        raise ValueError("different panel, context or split count")
    by_task = result["by_task"]
    if set(by_task) != set(TASKS):
        raise ValueError("missing development task")
    for task, row in by_task.items():
        key, skill = ("rmse", "r2") if task == "regression" else ("log_loss", "normalized_accuracy")
        if (
            set(row) != {key, skill, "relative_loss"}
            or not all(type(v) in (float, int) and math.isfinite(v) for v in row.values())
            or row["relative_loss"] < 0
            or row[key] < 0
            or row[skill] > 1
            or (task != "regression" and row[skill] < -1)
        ):
            raise ValueError("invalid development score")
    loss = fmean(by_task[t]["relative_loss"] for t in TASKS)
    if (
        not all(
            type(result[key]) in (float, int)
            for key in ("loss", "seconds", "full_length_relative_loss")
        )
        or result["loss"] != loss
        or not 0 <= result["full_length_relative_loss"] < math.inf
        or not 0 < result["seconds"] < math.inf
    ):
        raise ValueError("invalid aggregate development receipt")
    if scope != "fast":
        # The unweighted mean across datasets must agree under either partition.
        short = result["short_length_relative_loss"]
        full_count = sum(AT_CAP[scope])
        tasks_total = math.fsum(
            by_task[t]["relative_loss"] * n for t, n in zip(TASKS, (29, 7, 12), strict=True)
        )
        if (
            type(short) not in (int, float)
            or not 0 <= short < math.inf
            or not math.isclose(
                tasks_total,
                full_count * result["full_length_relative_loss"] + (48 - full_count) * short,
                rel_tol=1e-12,
                abs_tol=1e-12,
            )
        ):
            raise ValueError("inconsistent development length breakdown")
    return loss


def trajectory(reviews):
    """Decision after every scheduled observation. A tie resets the rising-loss count."""
    streak = 0
    best = previous = None
    for i, record in enumerate(reviews):
        step = record["step"]
        if type(step) is not int or step != i * EVERY:
            raise ValueError("missing, repeated or out-of-order development check")
        loss = validate(record["fast"], "fast")
        if best is None or loss < best[0]:
            best = (loss, step)
        streak = streak + 1 if previous is not None and loss > previous else 0
        if streak >= 2 and i + 1 < len(reviews):
            raise ValueError("finished updates after a development stop")
        previous = loss
    if not best:
        raise ValueError("no development baseline")
    return dict(best_step=best[1], best_loss=best[0], increases=streak, stop=streak >= 2)


def boundary(entry, final, stage):
    if stage not in ("A", "B", "C"):
        raise ValueError("unknown curriculum boundary")
    baseline = validate(entry, stage)
    loss = validate(final, stage)
    return dict(stage=stage, baseline=baseline, loss=loss, stop=loss > baseline)
