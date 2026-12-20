"""Recheck the three stage-local cursors against every proposed chain.

No model calls. The underlying inputs are frozen window specifications.
The first chain in each stage is also checked after skipping its first
window, as would happen on a restore after that checkpoint.
"""

import hashlib
import json
import sys
from dataclasses import replace
from pathlib import Path

from check_refills import PLAN
from graph_supply import curriculum, relay, session_inventory
from height_cost import check, read, write


def verify(plan, out):
    raw = (plan / "windows.jsonl").read_bytes()
    check(hashlib.sha256(raw).hexdigest() == PLAN, "unexpected screened inventory")
    rows = list(map(json.loads, raw.splitlines()))
    totals = read(plan, "schedule")
    layout = curriculum.Layout((49_057_200, 822_400, 120_400), 3670001)
    jobs = list(layout.chains(12, later_width=3))
    reports = []
    for stage, summary, producers, depth in zip(
        "ABC", totals, (51, 16, 12), (96, 48, 48), strict=True
    ):
        inv = session_inventory.Inventory([r for r in rows if r["stage"] == stage])
        check(
            summary["stage"] == stage and inv.sha256 == summary["plan_sha256"], "wrong stage digest"
        )
        cursor = groups = total = chains = 0
        for seq in jobs:
            if seq[0].stage != stage:
                continue
            cases = [
                replace(
                    w.case(recipe="C128M6", screened=True, measured=True, balanced=True),
                    workers=producers,
                    pages=depth,
                )
                for w in seq
            ]
            series = relay.Series(cases)
            inv.verify(cursor, series)
            if chains == 0:
                inv.verify(cases[0].count, relay.Series(cases[1:]))
                try:
                    inv.verify(cases[0].count, series)
                except ValueError as exc:
                    check("inventory" in str(exc), "wrong skip reason")
                else:
                    raise ValueError("accepted repeated window")
            cursor += series.total
            groups += len(series.groups)
            chains += 1
            total += len(cases)
            if chains % 10 == 0:
                print(f"stage={stage} windows={total} tables={cursor}", flush=True)
        inv.boundary(cursor)
        check(
            cursor == inv.count == int(summary["tables"])
            and total == int(summary["windows"])
            and groups == int(summary["groups"]),
            "missing planned input",
        )
        reports.append(
            dict(
                stage=stage,
                workers=producers,
                pages=depth,
                chains=chains,
                windows=total,
                groups=groups,
                tables=cursor,
                plan_sha256=inv.sha256,
                continued=True,
                repeated_refused=True,
            )
        )
    out.mkdir()
    write(out, "optimizer-inventory", reports)


if __name__ == "__main__":
    verify(*map(Path, sys.argv[1:]))
