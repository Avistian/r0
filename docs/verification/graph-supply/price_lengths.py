"""What does an explicitly longer Stage A cost on the 12-window plan?

These variants have new shapes. Use the same price coefficients, heavier
window ratios and fresh session packing for each. Never carry the wait flags
or GPU qualification of another distribution to the proposed variants.
"""

import csv
import hashlib
import json
import sys
from fractions import Fraction as Q
from pathlib import Path

import check_refills
from check_refills import cost, need, read, same


def weights(layout, variants, ref):
    raw = layout.read_bytes()
    need(hashlib.sha256(raw).hexdigest() == check_refills.PLAN, "wrong stage inventory")
    baseline = [w for w in map(json.loads, raw.splitlines()) if w["stage"] == "A"]
    need(len(baseline) == 1227, "incomplete Stage A")
    for record in read(variants, "length-plans"):
        bp = int(record["extra_bp"])
        text = (variants / f"extra-{bp}.jsonl").read_bytes()
        need(hashlib.sha256(text).hexdigest() == record["sha256"], "wrong height settings")
        rows = list(map(json.loads, text.splitlines()))
        for new, old in zip(rows, baseline, strict=True):
            for k in (
                "tables",
                "seed",
                "first",
                "classification",
                "regression",
                "binary",
                "equal",
                "rare",
            ):
                need(new[k] == old[k], "changed quotas or order")
            if bp == 0:
                for k in (
                    "groups",
                    "rows",
                    "features",
                    "cells",
                    "flops",
                    "rows_ge_1024",
                    "width_512",
                ):
                    need(new[k] == old[k], "zero-height-change control failed")
            need(new["stage"] == "A" and new["tables"] > 0, "invalid table count")
        need(
            sum(w["rows_ge_1024"] for w in rows) == int(record["rows_ge_1024"]),
            "incorrect coverage",
        )
        weight = [
            max(Q(w[k], int(ref[k])) for k in ("tables", "groups", "cells", "flops")) for w in rows
        ]
        yield bp, weight


def prices(layout, variants, folder, combined):
    (ref,) = read(folder, "linked-summary")
    inventory = list(weights(layout, variants, ref))
    need([bp for bp, _ in inventory] == [0, 100, 250, 500, 1000], "unexpected height laws")
    (wall,) = [Q(r["wall_s"]) for r in read(folder, "a100-packets") if r["phase"] == "linked"]
    early = check_refills.classify(read(folder, "refill-wait"), "rate", ("charged", "warm"))
    baseline = read(combined, "balanced-deeper-refill-combined")
    chosen = set()
    for r in baseline:
        n = int(r["cores"])
        if r["scenario"] != "budget" or int(r["depth"]) != 12 or n < 54:
            continue
        delay = int(r["slowdown_pct"])
        need((n, delay) not in chosen, "duplicate price")
        chosen.add((n, delay))
        rates = [early["budget", n, d, "charged"] for d in (3, 6, 12)]
        period = max(
            Q(ref["seconds"]),
            Q(ref["proposal_wall_s"]) / (n - 3),
            *(Q(s["max_seconds_per_12k"]) for s in rates),
        ) * Q(100 + delay, 100)
        fill = max(wall - Q(ref["seconds"]), *(Q(s["max_setup_s"]) for s in rates))
        previous = Q(r["a_usd"])
        for bp, plan in inventory:
            bill = cost(plan, period, 12, fill, n)
            extra = bill["a_usd"] - previous
            if bp == 0:
                same(r["a_usd"], bill["a_usd"])
            total = Q(r["reduced_usd"]) + extra
            yield dict(
                cores=n,
                linear=n > 56,
                slowdown_pct=delay,
                extra_bp=bp,
                a_usd=bill["a_usd"],
                sessions=bill["sessions"],
                incremental_usd=extra if bp else 0,
                total_usd=total,
                margin=1250 - total,
                net_a_tables_s=bill["net_tables_s"],
                input_wait="UNMEASURED" if bp else "MODELED",
            )
    need(
        chosen == {(n, d) for n in (54, 56, 62, 64) for d in (0, 10, 20)},
        "missing hosts or duration",
    )


def run(layout, variants, folder, combined, out):
    records = list(prices(layout, variants, folder, combined))
    need(len(records) == 60, "missing results")
    out.mkdir()
    with (out / "length-refill.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, records[0], lineterminator="\n")
        writer.writeheader()
        for row in records:
            writer.writerow(
                {k: format(float(v), ".10g") if isinstance(v, Q) else v for k, v in row.items()}
            )


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
