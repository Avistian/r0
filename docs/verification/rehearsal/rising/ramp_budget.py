"""What if the learner stays at smaller target means longer? No training or price promises."""

import math
from collections import Counter
from itertools import accumulate, pairwise

TARGET = 50_000_000
BLOCK = 200
SPLITS = (
    (45_000_000, 3_500_000, 1_500_000),
    (47_500_000, 2_000_000, 500_000),
    (48_500_000, 1_250_000, 250_000),
    (49_000_000, 800_000, 200_000),
    (49_057_200, 822_400, 120_400),
    (49_250_000, 500_000, 250_000),
    (49_300_000, 500_000, 200_000),
    (49_250_000, 600_000, 150_000),
    (49_500_000, 400_000, 100_000),
    (49_750_000, 200_000, 50_000),
)
EXPOSURE = (
    "rows",
    "features",
    "cells",
    "cheap",
    "wide",
    "over_4096",
    "over_25000",
    "over_50000",
    "long_wide",
)
DOLLARS = ("small", "larger", "slow", "faster", "overhead", "exact_usd")


def allocation(sizes, total, power):
    """Time at original position u runs to u**(1/power). Round cumulative edges."""
    if (
        type(total) is not int
        or total < 1
        or total % BLOCK
        or not sizes
        or type(power) is not int
        or power not in (1, 2, 3)
        or any(type(n) is not int or n < 1 for n in sizes)
    ):
        raise ValueError("invalid ramp allocation")
    n = sum(sizes)
    edges = [
        BLOCK * round(total / BLOCK * (i / n) ** (1 / power)) for i in accumulate(sizes, initial=0)
    ]
    counts = [b - a for a, b in pairwise(edges)]
    if not all(counts) or sum(counts) != total:
        raise ValueError("empty phase in ramp allocation")
    return counts


def clocks(timing, reviews):
    seconds = [float(r["worker_seconds"]) for r in reviews if r["stage"] == timing["stage"]]
    remaining = float(timing["worker_s"]) - float(timing["active_s"]) - sum(seconds)
    if not seconds or not 0 <= remaining < math.inf or any(not 0 < x < math.inf for x in seconds):
        raise ValueError("invalid synchronous review time")
    return remaining, sum(seconds)


def valid(b):
    n = b["tables"]
    if (
        not all(0 < b[key] < math.inf for key in ("rate", "ratio", "paper_peak_s", "supply_s"))
        or not 0 <= b["overhead_s"] < math.inf
        or not 0 <= b["wait_s"] < b["active_s"] < math.inf
        or not 0 < b["mfu"] <= 1
        or not 0 < b["steps"] <= n
        or not 0 <= b["over_50000"] <= b["over_25000"] <= b["over_4096"] <= n
        or not 0 <= b["long_wide"] <= b["wide"] <= n
        or not 0 <= b["cheap"] <= n
        or not n <= b["rows"] <= 60000 * n
        or not n <= b["features"] <= 512 * n
        or not n <= b["cells"] <= 60000 * 512 * n
    ):
        raise ValueError("invalid phase evidence")


def stage(bands, total, power, *, seconds=0.0, exact=0, late=False):
    """For each size range, charge whichever is slower, supply or model."""
    if (
        type(exact) is not int
        or exact < 0
        or exact % BLOCK
        or (exact and (not 0 < seconds < math.inf or not bands or bands[0]["stage"] != "C"))
    ):
        raise ValueError("invalid training boundary")
    if late and (len(bands) != 4 or bands[0]["stage"] != "A"):
        raise ValueError("late A requires four evidence periods")
    if type(total) is not int:
        raise ValueError("invalid training allocation")
    sizes = (
        allocation([90, 5, 3, 2], total, 1)
        if late
        else allocation([q["tables"] for q in bands], total - exact, power)
    )
    first = bands[0]
    counts = Counter()
    for b, n in zip(bands, sizes, strict=True):
        valid(b)
        cost = b["rate"] * b["ratio"]
        if any(b[key] != first[key] for key in ("stage", "rate", "mfu")):
            raise ValueError("inconsistent phase evidence")
        scale = n / b["tables"]
        model = b["paper_peak_s"]
        large = max(model / b["mfu"], b["supply_s"])
        optimistic = max(model / 0.30, b["supply_s"])
        overhead = b["overhead_s"]
        counts.update(
            {
                k: b[k] * scale
                for k in (*EXPOSURE, "steps", "active_s", "wait_s", "supply_s", "paper_peak_s")
            }
        )
        counts.update(
            small=(b["active_s"] + overhead) * scale * cost,
            larger=(large + overhead) * scale * cost,
            faster=(optimistic + overhead) * scale * cost,
            slow=(large / 0.85 + overhead) * scale * cost,
            overhead=overhead * scale * cost,
        )
    wait = counts["wait_s"] / counts["active_s"]
    counts["exact_usd"] = 0
    if exact:
        # Count one separate 200-table block per reserve, inside C. Reuse an
        # earlier live boundary measurement even for the optimistic scenario.
        added = exact * seconds * cost
        setup = exact * first["overhead_s"] / first["tables"] * cost
        counts.update(
            rows=exact * 60000,
            features=exact * 512,
            cells=exact * 60000 * 512,
            over_4096=exact,
            over_25000=exact,
            over_50000=exact,
            wide=exact,
            long_wide=exact,
            steps=5 * exact // BLOCK,
            exact_usd=added,
            small=added + setup,
            larger=added + setup,
            faster=added + setup,
            slow=added / 0.85 + setup,
            overhead=setup,
        )
    return dict(
        stage=first["stage"],
        tables=total,
        early=sizes[0],
        early_steps=sizes[0] * first["steps"] / first["tables"],
        wait=wait,
        # Keep the empirical full-size reserve out of these variable-shape clocks.
        at_30_tps=(total - exact) * 0.30 / counts["paper_peak_s"],
        supply_tps=(total - exact) / counts["supply_s"],
        input_ceiling=counts["paper_peak_s"] / counts["supply_s"],
        phases=sizes,
        exact=exact,
        **counts,
    )


def project(bands, targets, power, *, seconds, exact=BLOCK, late=False):
    if (
        len(targets) != 3
        or sum(targets) != TARGET
        or any(type(n) is not int or n < BLOCK or n % BLOCK for n in targets)
    ):
        raise ValueError("invalid training allocation")
    if type(exact) is not int or exact < BLOCK or exact % BLOCK or not 0 < seconds < math.inf:
        raise ValueError("invalid training boundary")
    stages = [
        stage(
            bands[s],
            n,
            power,
            seconds=seconds,
            exact=exact if s == "C" else 0,
            late=late and s == "A",
        )
        for s, n in zip("ABC", targets, strict=True)
    ]
    if [q["stage"] for q in stages] != list("ABC"):
        raise ValueError("missing stage evidence")
    keys = (*DOLLARS, *EXPOSURE, "early_steps", "steps")
    values = {k: sum(r[k] for r in stages) for k in keys}
    return dict(stages=stages, power=power, equal=13 * targets[0] // BLOCK, **values)


def proposals(inputs, seconds):
    results = []
    for name, power in (
        ("Linear", 1),
        ("Quadratic", 2),
        ("Cubic", 3),
        ("Flat A, quadratic B/C", 2),
        ("Flat A/B/C", 1),
        ("Late A, quadratic B/C", 2),
    ):
        bands = inputs["rising"]
        if name == "Flat A/B/C":
            bands = inputs["control"]
        elif name.startswith("Flat"):
            bands = dict(bands, A=inputs["control"]["A"])
        elif name.startswith("Late"):
            bands = dict(bands, A=inputs["control"]["A"] + bands["A"][1:])
        for t in SPLITS:
            q = project(bands, t, power, seconds=seconds, late=name.startswith("Late"))
            results.append(dict(law=name, **q))
    return results


def from_periods(rows):
    """Recreate all 60 scenarios from the aggregate course table."""
    inputs = {}
    lines = iter(rows)
    for arm, goals, pieces in [
        ("control", (981200, 16400, 2400), 1),
        ("rising", (900000, 70000, 30000), 4),
    ]:
        inputs[arm] = {}
        for s, goal in zip("ABC", goals, strict=True):
            group = inputs[arm][s] = []
            offset = 0
            for _ in range(pieces):
                row = next(lines, None)
                if (
                    not row
                    or row["arm"] != arm
                    or row["stage"] != s
                    or int(row["start"]) != offset
                    or int(row["end"]) - offset != int(row["tables"])
                ):
                    raise ValueError("unexpected period")
                piece = dict(stage=s, tables=int(row["tables"]))
                for key in (
                    *EXPOSURE,
                    "steps",
                    "rate",
                    "ratio",
                    "mfu",
                    "paper_peak_s",
                    "active_s",
                    "supply_s",
                    "wait_s",
                    "overhead_s",
                ):
                    piece[key] = float(row[key])
                valid(piece)
                group.append(piece)
                offset = int(row["end"])
            if offset != goal:
                raise ValueError("incomplete periods")
    if next(lines, None) is not None:
        raise ValueError("extra period")
    # Earlier 60k x 512 live A100 measurement in graph-supply/gate-live.csv.
    return proposals(inputs, 363.018848 / 30)


if __name__ == "__main__":
    import argparse
    import csv
    import sys
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("periods", type=Path)
    with parser.parse_args().periods.open() as stream:
        models = from_periods(csv.DictReader(stream))
    report = csv.writer(sys.stdout, lineterminator="\n")
    fields = [
        "small",
        "larger",
        "slow",
        "faster",
        "cheap",
        "over_4096",
        "over_25000",
        "over_50000",
        "long_wide",
    ]
    report.writerow(["law", "A", "B", "C", *fields])
    for q in models:
        report.writerow(
            [q["law"], *[s["tables"] for s in q["stages"]], *[round(q[k], 2) for k in fields]]
        )
