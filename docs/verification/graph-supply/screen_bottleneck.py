"""Account for every attempt in the 120k masking and support-screen trial."""

import csv
import gzip
import json
import math
import sys
from pathlib import Path

from graph_supply_audit import contexts, report, worker_cost


def rows(directory, name):
    with (directory / (name + ".csv")).open() as stream:
        return list(csv.DictReader(stream))


def study(source, fit, out):
    trace = source / "supply.jsonl.gz"
    receipt = json.loads((source / "screened-receipt.json").read_text())
    (model,) = rows(fit, "fit-receipt")
    if (
        contexts.digest(trace) != receipt["trace"]
        or receipt["trace"] != model["trace"]
        or receipt["plan"] != model["plan"]
        or model["recipe"] != "C128M6"
    ):
        raise ValueError("unmatched screened supply")
    ratios = {r["group"]: float(r["ratio"]) for r in rows(fit, "host-ratios")}

    def events():
        with gzip.open(trace) as stream:
            for r in map(json.loads, stream):
                if r["section"] in ("attempt", "extra-attempt"):
                    r["wall"] = r["cpu"] * ratios[worker_cost.role(r)]
                    yield r

    costs = worker_cost.census(events())
    total = costs["all"]
    baseline = rows(source, "screened-cost")

    def count(key):
        return sum(int(r[key]) for r in baseline)

    if (
        total["proposals"] != count("proposals")
        or total["delivered"] != count("retained")
        or total["delivered"] != 120000
        or total["refused"] != count("raw") + count("simple") + count("two_level")
        or total["surplus"]
        or costs.keys() != ratios.keys()
        or not math.isclose(total["cpu_s"], sum(float(r["cpu_s"]) for r in baseline), rel_tol=1e-8)
    ):
        raise ValueError("worker census differs from the original support check")
    records = []
    for name in sorted(costs):
        record = dict(group=name, **costs[name])
        for key in ("filter_s", "pack_s"):
            record["local_wall_" + key] = record.pop(key)
        records.append(record)
    limits = []
    for r in rows(fit, "window-queue"):
        if not r["target_mfu_pct"]:
            continue
        rate = total["delivered"] / float(r["active_learner_s"])
        limit = worker_cost.bound(total, workers=61, target=rate)
        if (
            int(r["workers"]) != 61
            or int(r["tables"]) != total["delivered"]
            or not math.isclose(float(r["service_s"]), total["service_s"], rel_tol=1e-8)
            or not math.isclose(
                float(r["ideal_sustained_wait_floor_pct"]), limit["ideal_wait_pct"], abs_tol=1e-6
            )
        ):
            raise ValueError("inconsistent service or wait")
        limits.append(dict(target_mfu_pct=int(r["target_mfu_pct"]), **limit))
    if [r["target_mfu_pct"] for r in limits] != [30, 50]:
        raise ValueError("incomplete MFU grid")
    out.mkdir(exist_ok=False)
    report._write(out, "screen-costs", records)
    report._write(out, "screen-limits", limits)


if __name__ == "__main__":
    study(*map(Path, sys.argv[1:]))
