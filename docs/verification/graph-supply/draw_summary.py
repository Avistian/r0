"""Audit the paired reuse experiment without loading the graph code or timing libraries."""

import csv
import math
import sys
from pathlib import Path


def check(ok):
    if not ok:
        raise ValueError("unmatched or invalid draw comparison")


def paired(path):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    check(len(rows) == 96)
    seen = set()
    for i in range(48):
        a, b = rows[i * 2 : i * 2 + 2]
        if i % 2:
            a, b = b, a
        check(a["variant"] == "fresh" and b["variant"] == "four")
        check(
            all(
                a[k] == b[k]
                for k in ("seed", "number", "gid", "selection", "rows", "width", "tag", "tables")
            )
        )
        check(
            a["selection"] not in seen and int(a["number"]) == i and a["tag"] in ("rare", "other")
        )
        seen.add(a["selection"])
        for r in (a, b):
            n = int(r["tables"])
            x = float(r["worker_cpu_s"])
            check(2 <= n <= 4 and math.isfinite(x) and x > 0)
            check(1 <= int(r["fits"]) <= n and int(r["fits"]) + int(r["disjoint"]) == n)
            check(0 <= int(r["continuation_refused"]) <= int(r["refused"]))
        check(int(a["disjoint"]) == 0 and int(a["continuation_refused"]) == 0)
        yield a, b


def comparisons(stage, path):
    groups = list(paired(path))
    for stratum in ("all", "rare", "other"):
        pairs = [(a, b) for a, b in groups if stratum == "all" or a["tag"] == stratum]
        if len(pairs) < 2:
            raise ValueError("too few matched groups for sensitivity")
        before = [float(a["worker_cpu_s"]) for a, b in pairs]
        after = [float(b["worker_cpu_s"]) for a, b in pairs]
        omitted = [
            100 * (1 - (sum(after) - b) / (sum(before) - a))
            for a, b in zip(before, after, strict=True)
        ]
        yield dict(
            stage=stage,
            stratum=stratum,
            pairs=len(pairs),
            tables=sum(int(a["tables"]) for a, b in pairs),
            fresh_fits=sum(int(a["fits"]) for a, b in pairs),
            four_fits=sum(int(b["fits"]) for a, b in pairs),
            additional_draws=sum(int(b["disjoint"]) for a, b in pairs),
            fresh_refused=sum(int(a["refused"]) for a, b in pairs),
            four_refused=sum(int(b["refused"]) for a, b in pairs),
            continuation_refused=sum(int(b["continuation_refused"]) for a, b in pairs),
            fresh_cpu_s=round(sum(before), 6),
            four_cpu_s=round(sum(after), 6),
            saving_pct=round(100 * (1 - sum(after) / sum(before)), 4),
            faster_groups=sum(a > b for a, b in zip(before, after, strict=True)),
            leave_one_out_low_pct=round(min(omitted), 4),
            leave_one_out_high_pct=round(max(omitted), 4),
        )


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Supply one or both draw-pairs CSV paths.")
    writer = None
    for file in sys.argv[1:]:
        path = Path(file)
        stage = path.stem.split("-")[-1].upper()
        check(stage in ("B", "C"))
        for row in comparisons(stage, path):
            if writer is None:
                writer = csv.DictWriter(sys.stdout, fieldnames=row, lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
