"""Cross-check specialist table counts and update limits in the full plan."""

import hashlib
import json
import sys
from pathlib import Path

from check_refills import PLAN, need
from graph_supply import session_inventory
from height_cost import write


def verify(plan, out):
    raw = plan.read_bytes()
    need(hashlib.sha256(raw).hexdigest() == PLAN, "different scheduled inputs")
    windows = list(map(json.loads, raw.splitlines()))
    bounds = []
    for stage in "ABC":
        rows = [r for r in windows if r["stage"] == stage]
        inv = session_inventory.Inventory(rows)
        for key in ("classification", "regression"):
            head = key == "classification"
            counts = [r[key] for r in rows]
            need(inv.goal(head) == sum(counts), "different specialist assignments")
            target = 128
            limit = sum((n + target - 1) // target for n in counts)
            need(inv.max_steps(head, target) == limit, "different step limit")
            bounds.append(
                dict(
                    stage=stage,
                    specialist=key,
                    target=target,
                    windows=len(counts),
                    tables=sum(counts),
                    step_limit=limit,
                    plan_sha256=inv.sha256,
                )
            )
    need(sum(r["tables"] for r in bounds) == 50_000_000, "incorrect allocation")
    out.mkdir()
    write(out, "specialist-limits", bounds)


if __name__ == "__main__":
    verify(*map(Path, sys.argv[1:]))
