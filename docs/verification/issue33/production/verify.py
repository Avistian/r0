"""Small standard-library consistency checks that require only the public summaries."""

import csv
from pathlib import Path
from statistics import median

from supply import deadlines

if not __debug__:
    raise RuntimeError("Run with assertions enabled")

arrivals = {i: (3 if i == 2 else 0) for i in range(8)}
trace, late = deadlines(list(range(8)), arrivals, [0, 4])
assert late == [2]
assert [r["deficit"] for r in trace] == [0, 0]
assert trace[0]["lead_s"] == 3
assert deadlines([0, 1, 4, 3, 2, 5, 6, 7], arrivals, [0, 4])[1] == []
trace, late = deadlines(list(range(8)), dict(enumerate([-2, -1, 0, 1, 2, 2, 3, 4])), [0, 2])
assert [r["deficit"] for r in trace] == [1, 2]
assert late == [3, 6, 7]


def rows(name):
    with Path(name + ".csv").open(newline="") as f:
        return list(csv.DictReader(f))


training = rows("training")
assert len(training) == 33
cases = rows("cases")
assert len(cases) == 12
for group in rows("medians"):
    matched = [
        r for r in cases if (r["workers"], r["policy"]) == (group["workers"], group["policy"])
    ]
    assert sorted(r["repeat"] for r in matched) == ["1", "2", "3"]
    for key in group.keys() - {"workers", "policy"}:
        assert float(group[key]) == median(float(r[key]) for r in matched)
for r in rows("scenarios"):
    n = int(r["tasks"])
    assert n in (100_000, 1_000_000)
    assert int(r["upfront"]) == (n if r["mode"] == "all-compact" else 8)
    compute = float(r["cpu_prepare_h"]) * 3.312 + float(r["gpu_h"]) * 6.0012
    storage = float(r["disk_gib"]) * (float(r["gpu_h"]) + 24) * 0.000125
    assert abs(float(r["modeled_usd"]) - (compute + storage + 12.24)) < 1e-8
assert len(rows("scenarios")) == 6
delivery = rows("delivery")
assert len(delivery) == 21
for r in delivery:
    assert int(r["generated"]) + int(r["reads"]) == (60 if r["mode"].startswith("saved") else 48)
print("PASS: supply deadlines, medians, projected costs and delivery accounting")
