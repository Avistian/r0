"""Reconcile paired ledgers and measure effective breadth without changing delivery."""

import argparse
import json
from pathlib import Path

from concentrated import load
from effective import STAGES, review, write_csv
from joint_validation import checked
from paired_report import csv_rows


def decisions(rows, book):
    index = {int(r["address"]): r for r in book}
    if len(index) != len(book) or len(book) != len(rows):
        raise ValueError("unmatched proposal count")
    result = []
    for row in rows:
        record = index.pop(row["address"], None)
        if (
            not record
            or record["identity"] != row["identity"]
            or record["accepted"] != str(int(row["accepted"]))
            or record["delivered"] not in ("0", "1")
            or record["delivered"] == "1"
            and not row["accepted"]
        ):
            raise ValueError("unmatched proposal decision")
        result.append(dict(row, delivered=record["delivered"] == "1"))
    return result


def reconcile(rows, totals, families):
    def counts(group):
        return len(group), sum(r["accepted"] for r in group), sum(r["delivered"] for r in group)

    def expected(record):
        return tuple(int(record[k]) for k in ("attempts", "accepted", "delivered"))

    groups = {}
    for row in rows:
        groups.setdefault((row["family"], row["task"]), []).append(row)
    if (
        counts(rows) != expected(totals)
        or len(groups) != len(families)
        or {k: counts(group) for k, group in groups.items()}
        != {(r["family"], r["task"]): expected(r) for r in families}
    ):
        raise ValueError("proposal totals changed")


def run(o, w, out):
    out.mkdir()
    tables = {"primary": [], "nine": [], "control": []}
    for j in range(48, 64):
        src = o / f"paired{j}"
        dest = out / f"block{j}"
        dest.mkdir()
        stats = json.loads((src / "stats.json").read_bytes())
        shared = [r for part in load(o, j) for r in part]
        control = checked(o / f"bank{j}", w, j)[2]["breadth"]
        for name, table in tables.items():
            rows = decisions(
                control if name == "control" else shared, csv_rows(src / f"{name}-delivery.csv")
            )
            reconcile(rows, stats[name]["counts"], csv_rows(src / f"{name}-family.csv"))
            data = review(dest, name, rows)
            for stage in STAGES:
                d = data[stage]
                b = d["behavior"]["0.05"]
                table.append(
                    dict(
                        block=j,
                        stage=stage,
                        n=d["n"],
                        reserved=d["reserved"],
                        structural_cells=d["structure"]["cells"],
                        structural_entropy=d["structure"]["entropy"],
                        **{f"cells_{k}": v["cells"] for k, v in d["behavior"].items()},
                        entropy=b["entropy"],
                        collision=b["collision"],
                        top10=b["top10"],
                        mixed=d["members_in_mixed"],
                        **{f"at_{k}": b["curve"][str(k)] for k in (100, 250, 500, 1000, 1008)},
                    )
                )
        print(j, flush=True)
    for name, table in tables.items():
        write_csv(out / f"{name}.csv", table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "numeric", "out"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    run(args.root, args.numeric, args.out)
