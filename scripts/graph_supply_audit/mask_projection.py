"""What if the local missing-value cost transfers to the earlier A100 trial?

Use one whole 10k cycle as the unit. This is a sensitivity, not a measured
production rate. No local speed increase is ever credited to the A100.
"""

import argparse
import csv
import hashlib
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from graph_supply import forest, observation

from . import envelope, exposure, report, soak, worker_cost


def surcharge(control, candidate):
    for r in (control, candidate):
        if r["delivered"] != 10000 or not all(0 < r[k] < math.inf for k in ("cpu_s", "service_s")):
            raise ValueError("unmatched CPU cycle")
    return max(1.0, *(candidate[k] / control[k] for k in ("cpu_s", "service_s")))


def inventory(rows):
    if [(r["stage"], r["recipe"], int(r["tables"]), int(r["workers"])) for r in rows] != [
        ("A", observation.RECIPE, 49_057_200, 53),
        ("B", "C", 822_400, 16),
        ("C", "C", 120_400, 12),
    ] or any(int(r["flops"]) <= 0 for r in rows):
        raise ValueError("wrong planned inventory")
    return tuple(int(r["tables"]) for r in rows)


def matched(a, b):
    if not a or a.keys() != b.keys():
        raise ValueError("unmatched delivery slots")
    return sum(a[i] == b[i] for i in a)


def cycle(path, recipe, label):
    series = soak.cycle(recipe, 2, 96)
    with TemporaryDirectory() as work:
        soak.audit(series, path, Path(work))
    costs = worker_cost.census(soak.stream(path))["all"]
    slots = {}
    first = prefill = None
    delivered = 0
    elapsed = 0.0
    for r in soak.stream(path):
        if r["section"] == "update":
            elapsed = r["elapsed"]
            delivered += len(r["slots"])
            if first is None:
                first = elapsed
            if prefill is None and delivered >= 1200:
                prefill = elapsed
        if r["section"] == "attempt" and r["status"] == "accepted":
            if label != "original" and r.get("filter_version") != forest.VERSION:
                raise ValueError("unmatched screening version")
            if ("observation" in r) != (recipe == observation.RECIPE and r["group"] != "equal"):
                raise ValueError("unmatched presentation version")
            slots[r["slot"]] = r["rows"], r["width"]
    if delivered != 10000 or len(slots) != delivered or first is None or prefill is None:
        raise ValueError("incomplete matched cycle")
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    return dict(
        trial=label,
        recipe=recipe,
        sha256=digest,
        first_s=first,
        first_1200_s=prefill,
        elapsed_s=elapsed,
        **costs,
    ), slots


def scenarios(audit, rows, factor):
    counts = inventory(rows)
    trial = envelope.linked_measurement(audit)
    later = [t for t in envelope.load(audit) if t.stage != "A"]
    if [m.stage for m in later] != ["B", "C"]:
        raise ValueError("unmatched long trials")
    work = [
        max(int(r["flops"]) / n, exposure.expected(r["recipe"], exposure.CAPS[r["stage"]])) / 1e9
        for n, r in zip(counts, rows, strict=True)
    ]
    for cores in (56, 48):
        study = worker_cost.resize(trial, cores, factor)
        for mode in ("refill", "triple-A"):
            for extra in (0.0, 0.1, 0.2):
                stages = [
                    envelope.price(
                        m,
                        n,
                        w,
                        mode=mode,
                        slowdown=extra,
                        span=40000 if m.stage == "A" else m.tables,
                    )
                    for m, n, w in zip([study, *later], counts, work, strict=True)
                ]
                a, b, c = stages
                later_cost = b["price"] + c["price"]
                forecast = a["price"] + later_cost
                row = dict(
                    measured=False,
                    recipe=observation.RECIPE,
                    proxy=study.phase,
                    cores_a=cores,
                    mode=mode,
                    slowdown_pct=100 * extra,
                    service_multiplier=factor,
                    service_ceiling=study.ceiling,
                    effective_a_tables_s=a["tables"] / a["work_s"],
                    a_usd=a["price"],
                    b_usd=b["price"],
                    c_usd=c["price"],
                    total_usd=forecast,
                    hours=sum(stage["hours"] for stage in stages),
                )
                for budget in (900, 1250):
                    row[f"margin_{budget}"] = budget - forecast
                    row[f"min_a_tables_s_{budget}"] = envelope.minimum_rate(
                        study, counts[0], budget - later_cost, mode=mode, span=40000
                    )
                yield row


def build(audit, schedule, control, original, repeated, out):
    with schedule.open() as f:
        rows = list(csv.DictReader(f))
    inventory(rows)
    soak.compare(original, repeated)
    baseline, ref = cycle(control, "C128", "control")
    first, a = cycle(original, observation.RECIPE, "original")
    second, b = cycle(repeated, observation.RECIPE, "replay")
    if a != b:
        raise ValueError("replay shapes changed")
    common = matched(ref, a)
    ratio = max(surcharge(baseline, first), surcharge(baseline, second))
    estimates = list(scenarios(audit, rows, ratio))
    out.mkdir(parents=True, exist_ok=False)
    report._write(
        out,
        "cycle-controls",
        [dict(r, matched_shape_slots=common) for r in (baseline, first, second)],
    )
    report._write(out, "masked-sensitivity", estimates)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("audit", "schedule", "control", "original", "repeated", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    build(**vars(p.parse_args()))
