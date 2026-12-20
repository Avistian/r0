"""Audit one combined Step 0f allocation. Each clock has a separate denominator."""

import math
import re

from . import feeder, sweep
from .clocks import check


def recovery(events):
    rows = events["gate-recovery"]
    check(len(rows) == 2, "both restored specialists")
    for cls, r in zip((True, False), rows, strict=True):
        check(
            r["classification"] is cls
            and r["step"] == 2
            and r["cursor"] == 8
            and r["saved_bytes"] > 0
            and all(
                re.fullmatch(r"[a-f0-9]{64}", r[k])
                for k in ("before", "changed", "after", "sha256")
            )
            and r["before"] == r["after"] != r["changed"],
            "sweep failed to restore warm optimizer and parameters",
        )
    return rows


def results(events, reconcile, wall):
    checks = recovery(events)
    steps, summary = sweep.results("gate", events)
    stages, total = feeder.results(events, reconcile, phase="gate")
    check(
        0 < summary["cold_s"] < math.inf
        and summary["seconds"]
        + summary["cold_s"]
        + total["seconds"]
        + sum(r["cold_s"] for r in stages)
        <= total["wall_s"]
        <= wall,
        "combined qualification clocks",
    )
    total.update(
        sweep_seconds=summary["seconds"],
        sweep_mfu_pct=summary["mfu_pct"],
        combined_pass=summary["passes"] and total["passed"],
    )
    return {
        "gate-steps": steps,
        "gate-synthetic": [summary],
        "gate-live": stages,
        "gate-summary": [total],
        "gate-recovery": checks,
    }
