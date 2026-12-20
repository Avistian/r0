"""Count observed minority classes on admitted synthetic typed binary supports.

Use after verifying each trace with its matching producer and audit version.
No scores, optimizer or network. A fit prefix can be shorter than the support.
"""

import argparse
import csv
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


def check(ok, why):
    if not ok:
        raise ValueError(why)


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def census(phase, stage, source, opener, expected, *, expected_rare=None):
    counts = defaultdict(Counter)
    highest = {"A": 4096, "B": 25000, "C": 60000}[stage]
    positions = set()
    with opener(source) as stream:
        for r in map(json.loads, stream):
            if r["section"] != "attempt" or r["status"] != "accepted":
                continue
            key = r["gid"], r["slot"]
            check(key not in positions, "duplicate admitted position")
            positions.add(key)
            m = r["rows"]
            fit = min(4096, max(3 * m // 4, m - 12000))
            check(128 <= m <= highest and fit == r["fit_rows"], "unexpected support")
            category = r["group"]
            check(stage == "A" or category != "equal", "Equal-weight outside Stage A")
            typed = category == "typed" and r["classes"] == 2
            binary = r["classes"] == 2
            lo = max(2, (32 * fit + 3071) // 3072)
            hi = 612 * fit // 3072
            if binary:
                n = r["min_class"]
                check(type(n) is int and 0 < n <= fit // 2, "invalid minority")
            else:
                n = 0
            if typed and (stage == "A" or expected_rare is not None):
                check(
                    n >= lo
                    and r.get("balance") == r.get("selected") == ("rare" if n <= hi else "other"),
                    "wrong minority constraint",
                )
            elif stage != "A":
                check(r.get("balance") is None, "unexpected minority constraint")
            high = "up-to-4096" if m <= 4096 else "4097-25000" if m <= 25000 else "25001-60000"
            for band in ("all", high):
                counts[band].update(
                    dict(
                        tables=1,
                        classification=int(r["classes"] != 0),
                        binary=int(binary),
                        typed_binary=int(typed),
                        below_minimum=int(typed and n < lo),
                        in_range=int(typed and lo <= n <= hi),
                        above_range=int(typed and n > hi),
                        other_binary_in_range=int(binary and not typed and lo <= n <= hi),
                        categorical=int(r["categories"] > 0),
                        wide=int(r["width"] >= 128),
                        equal=int(category == "equal"),
                    )
                )
    check(len(positions) == expected, "unexpected count")
    if expected_rare is not None:
        check(counts["all"]["in_range"] == expected_rare, "wrong planned minority total")
    checksum = digest(source)
    for name, row in sorted(counts.items()):
        check(
            row["in_range"] + row["below_minimum"] + row["above_range"] == row["typed_binary"],
            "unclassified typed task",
        )
        yield dict(
            phase=phase,
            stage=stage,
            height=name,
            **row,
            share_in_range=round(row["in_range"] / row["typed_binary"], 7)
            if row["typed_binary"]
            else None,
            trace=checksum,
        )


def run(audit, linked, long25, long60, out, local, balanced=False):
    check(not out.exists(), "choose a fresh file")
    samples = {r["phase"]: r for r in read(audit / "a100-packets.csv")}
    trials = {
        r["phase"]: r for r in read(audit / "variable.csv") + read(audit / "linked-summary.csv")
    }
    rows = []
    for phase, path in (("linked", linked), ("long25", long25), ("long60", long60)):
        check(samples[phase]["measurements_sha256"] == digest(path), "changed GPU receipt")
        trial = trials[phase]
        rows.extend(census(phase, trial["stage"], path, open, int(trial["tables"])))
    seen = set()
    for stage, name, dirname in local:
        check(
            stage in "ABC" and len(stage) == 1 and name not in seen,
            "invalid or duplicate local source",
        )
        seen.add(name)
        d = Path(dirname)
        counts = read(d / "cpu-supply.csv")
        total = sum(int(r["tables"]) for r in counts)
        quota = None
        if balanced and stage in ("B", "C"):
            plan = read(d / "long-plan.csv")
            check(
                len(plan) == len(counts)
                and all(
                    item["balance_version"] == "graph-supply-long-balance-v1"
                    and item["stage"] == stage
                    and item["tables"] == observed["tables"]
                    and item["seed"] == observed["seed"]
                    for item, observed in zip(plan, counts, strict=True)
                ),
                "unmatched minority plan",
            )
            quota = sum(int(r["rare"]) for r in plan)
        rows.extend(
            census(name, stage, d / "supply.jsonl.gz", gzip.open, total, expected_rare=quota)
        )
    with out.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--balanced",
        action="store_true",
        help="Check all local B/C tables against their declared minority quotas",
    )
    for key in ("audit", "linked", "long25", "long60", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument(
        "--local", action="append", nargs=3, metavar=("STAGE", "NAME", "DIRECTORY"), default=[]
    )
    run(**vars(p.parse_args()))
