"""Create small, aggregate development curves from complete, audited rehearsal reports."""

import argparse
import csv
import io
import json
import math
import re
from pathlib import Path
from statistics import fmean

from comparison_lesson import VERSIONS, check_reference, csv_rows

PANEL = "d31840e39c486cc91a005547f24cb507e99c6c55c855173266ace3e3c063ce6b"
METRICS = (
    "relative_loss",
    "binary_auc",
    "multiclass_auc",
    "regression_r2",
    "binary_log_loss",
    "multiclass_log_loss",
    "binary_normalized_accuracy",
    "multiclass_normalized_accuracy",
    "binary_relative_loss",
    "multiclass_relative_loss",
    "regression_relative_loss",
    "regression_rmse",
)
COUNTS = dict(control=(981200, 16400, 2400), rising=(900000, 70000, 30000))


def compact(point):
    """Allow only the four clocks, stage, named metrics and weights fingerprint."""
    q = {k: int(point[k]) for k in ("tables", "stage_tables", "updates", "stage_updates")}
    metrics = {k: float(point[k]) for k in METRICS}
    by_task = [metrics[t + "_relative_loss"] for t in ("binary", "multiclass", "regression")]
    if (
        point["stage"] not in ("A", "B", "C")
        or point["panel_sha256"] != PANEL
        or not re.fullmatch("[0-9a-f]{64}", point["weights_sha256"])
        or [int(point[k]) for k in ("context_cap", "datasets", "splits", "queries")]
        != [4096, 48, 2, 128]
        or not 0 <= q["stage_tables"] <= q["tables"] <= 1_000_000
        or not 0 <= q["stage_updates"] <= q["updates"] <= q["tables"]
        or bool(q["updates"]) != bool(q["tables"])
        or not all(math.isfinite(x) for x in metrics.values())
        or any(x < 0 for k, x in metrics.items() if k.endswith(("loss", "rmse", "auc")))
        or any(x > 1 for k, x in metrics.items() if k.endswith(("auc", "r2", "accuracy")))
        or not math.isclose(fmean(by_task), metrics["relative_loss"], abs_tol=1e-8)
    ):
        raise ValueError("invalid development observation")
    return dict(
        stage=point["stage"],
        **q,
        **{k: f"{v:.8f}" for k, v in metrics.items()},
        weights_sha256=point["weights_sha256"],
    )


def check_clocks(arm, readings):
    start = base = 0
    for stage, tables in zip("ABC", COUNTS[arm], strict=True):
        group = [q for q in readings if q["stage"] == stage]
        if not group or group[-1]["stage_tables"] != tables:
            raise ValueError("wrong stage exit")
        previous = -1 if stage == "A" else 0
        for point in group:
            tick = point["stage_updates"]
            if (
                point["stage_tables"] + start != point["tables"]
                or tick + base != point["updates"]
                or tick <= previous
            ):
                raise ValueError("inconsistent table and update clocks")
            previous = tick
        start += tables
        base += previous


def endpoint(arm, point):
    if (
        point["stage"] != "C"
        or int(point["tables"]) != 1_000_000
        or int(point["stage_tables"]) != COUNTS[arm][-1]
        or any(
            not re.fullmatch("[0-9a-f]{64}", point[k])
            for k in ("snapshot_sha256", "weights_sha256")
        )
    ):
        raise ValueError("need the verified final C checkpoint")
    return dict(
        arm=arm,
        weights=point["weights_sha256"],
        snapshot=point["snapshot_sha256"],
        tables=1_000_000,
    )


def metadata(arm, summary):
    curve(summary, arm)  # Check the panel, all clocks and the complete trajectory.
    files = json.loads((summary / "summary.json").read_bytes())["files"]
    return endpoint(arm, csv_rows(summary, files, "reference")[-1])


def curve(root, arm):
    manifest = json.loads((root / "summary.json").read_bytes())
    if (
        manifest["version"] != VERSIONS[arm]
        or manifest["curve"] != "COMPLETE"
        or manifest["tables"] != 1_000_000
    ):
        raise ValueError("requires a complete rehearsal")
    raw = csv_rows(root, manifest["files"], "reference")
    check_reference(raw, arm)
    points = [compact(p) for p in raw]
    check_clocks(arm, points)
    if points[-1]["updates"] != manifest["steps"]:
        raise ValueError("different optimizer total")
    result = io.StringIO()
    writer = csv.DictWriter(result, fieldnames=points[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(points)
    return result.getvalue().encode()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("arm", choices=VERSIONS)
    cli.add_argument("summary", type=Path)
    cli.add_argument("csv", type=Path)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    expected = curve(args.summary, args.arm)
    if args.check:
        if expected != args.csv.read_bytes():
            raise ValueError("curve does not match the verified reference")
    else:
        with args.csv.open("xb") as f:
            f.write(expected)
