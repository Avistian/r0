"""Check the frozen long-stage inventory independent of dispatch or observed labels."""

import argparse
import csv
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

from graph_supply import variable_pool
from graph_supply.curriculum import Layout


def check(ok, why):
    if not ok:
        raise ValueError(why)


def verify(plan, output):
    data = plan.read_bytes()
    check(
        hashlib.sha256(data).hexdigest()
        == "181b19ee8b37511531c4d5ffb5aae333104152efa980fc37637f82662081a05a",
        "different shape plan",
    )
    windows = list(map(json.loads, data.splitlines()))
    layout = Layout((49057200, 822400, 120400), 3670001)
    results = []
    # Absolute block index supplies a stable phase. The chosen policy continues
    # the 63 per 200 long-stage rotation over the Stage A address range.
    total = 49057200 // 200 * 63

    def target(n):
        quotient, remainder = divmod(n * 168, 295)
        return quotient + int(2 * remainder > 295)

    for stage in ("B", "C"):
        index = [r for r in windows if r["stage"] == stage]
        start = total
        count = binary = rare = tables = 0
        high = 0
        digest = hashlib.sha256()
        for row in index:
            window = layout.at(row["first"])
            base = window.case(recipe="C128M6")
            candidate = variable_pool.BalancedTall(**asdict(base))
            original = base.role
            new = candidate.role
            a = b = 0
            for slot in range(base.count):
                old_group, old_k, old_tag = original(slot)
                group, k, tag = new(slot)
                check(
                    (old_group, old_k, old_tag) == (group, k, None) and group != "equal",
                    "different task",
                )
                digest.update(f"{window.index}:{slot}:{group}:{k}:{tag}\n".encode())
                a += int(bool(k))
                b += int(k == 2)
                if (group, k) != ("typed", 2):
                    check(tag is None, "spurious minority constraint")
                    continue
                total += 1
                check(tag in ("rare", "other"), "missing constraint")
                rare += int(tag == "rare")
                check(
                    rare == target(total) - target(start), "minority quota differs from reference"
                )
                high = max(high, abs(295 * rare - 168 * (total - start)))
            check(a == row["classification"] and b == row["binary"], "changed class quotas")
            tables += base.count
            check(200 * (total - start) == 63 * tables, "changed typed binary count")
            count += a
            binary += b
        check(high < 295, "one-slot drift")
        results.append(
            dict(
                stage=stage,
                version=candidate.balance_version,
                windows=len(index),
                tables=tables,
                classification=count,
                regression=tables - count,
                binary=binary,
                typed_binary=total - start,
                rare=rare,
                other=total - start - rare,
                largest_prefix_gap=round(high / 295, 8),
                ordered_roles_sha256=digest.hexdigest(),
            )
        )
    with output.open("x") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    verify(**vars(p.parse_args()))
