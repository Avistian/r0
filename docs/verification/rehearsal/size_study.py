"""Verify the paired shape projection before rendering an offline comparison."""

import argparse
import csv
import json
import math
from pathlib import Path

HERE = Path(__file__).parent
STAGES = "ABC"
COUNTS = (49057200, 822400, 120400)
SPLITS = {
    "Production plan": COUNTS,
    "97 / 2.5 / 0.5": (48500000, 1250000, 250000),
    "96.5 / 3 / 0.5": (48250000, 1500000, 250000),
    "TabICLv2 proportions": (45454600, 3636400, 909000),
    "90 / 7 / 3": (45000000, 3500000, 1500000),
}
RATE = 0.00169196
PEAK = 312e12
NAMES = {
    "original": "Current sizes",
    "height-only-1": "Taller",
    "height-and-width-1": "Taller and wider",
}


def value(key, text):
    if key in {
        "stage",
        "population",
        "arm",
        "phase",
        "inventory",
        "sequence",
        "shape_sha256",
        "inventory_sha256",
    }:
        return text
    if key == "all_chains_fit_pages":
        return text == "True"
    if key in {"mean_rows", "mean_width", "median_rows"}:
        return float(text)
    return int(text)


def read(*names):
    for name in names:
        with (HERE / name).open() as stream:
            for row in csv.DictReader(stream):
                yield {k: value(k, v) for k, v in row.items()}


def check(stages, schedule):
    if (
        [r["stage"] for r in stages] != list(STAGES)
        or [r["tables"] for r in stages] != [981200, 16400, 2400]
        or len(schedule) != 18
    ):
        raise ValueError("unexpected projection length")
    for stage in stages:
        rows = [r for r in schedule if r["stage"] == stage["stage"]]
        if (
            len(rows) != 6
            or len({r["inventory"] for r in rows}) != 1
            or any(r["population"] != stage["arm"] for r in rows)
            or not stage["all_chains_fit_pages"]
        ):
            raise ValueError("inconsistent inventory or storage requirement")
        steps = set()
        orders = set()
        for arm in ("shuffled", "gradual"):
            part = [r for r in rows if r["arm"] == arm]
            if [r["phase"] for r in part] != ["first_30", "next_30", "last_40"]:
                raise ValueError("wrong phase order")
            if len({r["sequence"] for r in part}) != 1:
                raise ValueError("changed order")
            steps.add(sum(x["steps"] for x in part))
            orders.add(part[0]["sequence"])
            for k in ("tables", "rows", "features", "cells", "classification", "medium_flops"):
                expected = stage[k if k != "classification" else "classifications"]
                if sum(x[k] for x in part) != expected:
                    raise ValueError("different work or exposure")
            for r in part:
                if not (
                    math.isclose(r["mean_width"], r["features"] / r["tables"])
                    and math.isclose(r["mean_rows"], r["rows"] / r["tables"])
                ):
                    raise ValueError("incorrect weighted means")
        if len(steps) != 1 or len(orders) != 2:
            raise ValueError("invalid paired orders")


def project(stages, name, counts):
    """Each counted table has a stage. Scaling the grand total would price the wrong work."""
    if len(counts) != 3 or sum(counts) != 50000000 or any(n <= 0 or n % 200 for n in counts):
        raise ValueError("invalid 50M split")

    def scale(key):
        return [r[key] * n / r["tables"] for n, r in zip(counts, stages, strict=True)]

    out = dict(name=name, counts=counts, equal=counts[0] // 200 * 13)
    for profile in ("medium", "paper"):
        amounts = [work / PEAK * RATE for work in scale(profile + "_flops")]
        out[profile] = amounts
        out[profile + "_usd_at_peak"] = sum(amounts)
    for key in ("over_25000", "over_50000", "long_wide"):
        out[key] = sum(scale(key))
    return out


def candidate():
    name = "90 / 7 / 3"
    stages = list(read("followup/inventory-50.csv"))
    counts = SPLITS[name]
    if (
        [r["stage"] for r in stages] != list(STAGES)
        or tuple(r["tables"] for r in stages) != counts
        or any(r["arm"] != "allocation-90-7-3-v1" or not r["all_chains_fit_pages"] for r in stages)
    ):
        raise ValueError("unexpected full schedule")
    return dict(project(stages, name, counts), scheduled=True)


def data():
    sizes = list(read("height.csv", "width.csv"))
    seq = list(read("ramp.csv", "ascending.csv"))
    result = []
    for key, name in NAMES.items():
        stages = [r for r in sizes if r["arm"] == key]
        schedule = [r for r in seq if r["population"] == key]
        check(stages, schedule)
        item = dict(name=name, stages=stages, schedule=schedule)
        item["projections"] = [
            candidate() if key == "original" and k == "90 / 7 / 3" else project(stages, k, v)
            for k, v in SPLITS.items()
        ]
        for profile in ("medium", "paper"):
            key = profile + "_usd_at_peak"
            item[key] = item["projections"][0][key]
        result.append(item)
    return result


def page():
    raw = json.dumps(data(), separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    return (
        (HERE / "study.html.in")
        .read_text()
        .replace("%%DATA%%", raw)
        .replace("%%CSS%%", (HERE / "lesson.css").read_text())
        .replace("%%JS%%", (HERE / "study.js").read_text())
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    with parser.parse_args().out.open("x") as handle:
        handle.write(page())
