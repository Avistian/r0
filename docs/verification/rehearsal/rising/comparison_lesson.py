"""Render the two checked runs and the posted charges locally. No network access."""

import argparse
import csv
import hashlib
import io
import json
import math
from datetime import datetime, timedelta
from decimal import Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent
ANCHORS = [0, 50000, 650000, 890000, 981200, 997600, 1000000]
VERSIONS = {"control": "rehearsal-1m-v1", "rising": "rising-million-v4"}
PREVIOUS = {"15k-36701", "15k-36702"}


def charges(jobs, bill):
    """Distinguish charged hours, reservations and timing. Exclude unrelated checks."""
    start = datetime.fromisoformat(bill["start"])
    stop = datetime.fromisoformat(bill["end_exclusive"])
    entries = {name: Decimal(v) for name, v in bill["posted_usd"].items()}
    zero = Decimal(0)
    if (
        bill["status"] != "NOT_SETTLED"
        or stop <= start
        or any(not v.is_finite() or v < 0 for v in entries.values())
        or sum(entries.values(), zero) != Decimal(bill["total"])
    ):
        raise ValueError("invalid hourly bill")
    stage = entries.pop("staging", zero)
    all_jobs = {r["job"] for r in jobs}
    if not jobs or len(all_jobs) != len(jobs):
        raise ValueError("invalid job list")
    observed = sum((v for k, v in entries.items() if k in all_jobs), zero)
    other = sum(entries.values(), zero) - observed
    covered = []
    successful = []
    for r in jobs:
        t = datetime.fromisoformat(r["utc"])
        if (
            start <= t
            and t + timedelta(seconds=float(r["worker_seconds"])) <= stop
            and r["job"] in entries
        ):
            covered.append(r)
            if int(r["exit_code"]) == 0:
                successful.append(r)
    ratio = None
    if len(covered) == len(jobs) and successful:
        numerator = sum(entries[r["job"]] for r in successful)
        denominator = sum(Decimal(str(r["worker_modeled_usd"])) for r in successful)
        if numerator <= 0 or denominator <= 0:
            raise ValueError("invalid worker charge")
        ratio = float(numerator / denominator)
    return dict(
        posted=float(observed),
        staging=float(stage),
        extra=float(other),
        through=stop.isoformat(),
        status=bill["status"],
        covered=len(covered),
        jobs=len(jobs),
        ratio=ratio,
    )


def csv_rows(root, manifest, name):
    key = name + ".csv"
    raw = (root / key).read_bytes()
    if hashlib.sha256(raw).hexdigest() != manifest[key]:
        raise ValueError("modified " + name)
    return list(csv.DictReader(io.StringIO(raw.decode())))


def check_reference(rows, arm):
    lengths = (
        [[10000] + [40000] * 24 + [11200], [2400] * 6 + [2000], [1200] * 2]
        if arm == "control"
        else [
            [10000] + [40000] * 22 + [10000],
            [2400] * 29 + [400],
            [1200] * 8 + [800] * 2 + [1200] * 13 + [800] + [1200] * 2,
        ]
    )
    grid = [0]
    for stage in lengths:
        for n in stage:
            grid.append(grid[-1] + n)
    if [int(v["tables"]) for v in rows] != grid:
        raise ValueError("wrong checkpoint grid")
    if len({r["panel_sha256"] for r in rows}) != 1:
        raise ValueError("development panel changed")


def effort(points, windows, timings, dimensions, jobs):
    """Align the clocks at measured checkpoints. Never apportion a job across windows."""
    message = "cannot account for checkpoint resources"
    if int(points[0]["tables"]) or int(points[0]["updates"]):
        raise ValueError(message)
    cost = Decimal(0)
    delivered = 0
    endpoints = {}
    for job in jobs:
        payment = Decimal(str(job["worker_modeled_usd"]))
        count = int(job["delivered"])
        if (
            not payment.is_finite()
            or payment <= 0
            or count < 0
            or bool(int(job["exit_code"])) != (count == 0)
        ):
            raise ValueError(message)
        cost += payment
        if count:
            delivered += count
            endpoints[delivered] = (job["stage"], float(cost))

    result = [dict(tables=0, updates=0, cells=0, rows=0, active_s=0, worker_usd=0)]
    totals = {}
    for point, w in zip(points[1:], windows, strict=True):
        n = int(w["tables"])
        active = float(w["active_s"])
        stage = w["stage"]
        work = dict(rows=round(n * float(w["mean_rows"])), cells=round(n * float(w["mean_cells"])))
        prior = result[-1]
        tables = prior["tables"] + n
        updates = int(point["updates"])
        if not (
            n > 0
            and 0 < active < math.inf
            and work["cells"] >= work["rows"] >= n
            and tables == int(point["tables"])
            and prior["updates"] < updates <= tables
        ):
            raise ValueError(message)
        s, worker_usd = endpoints.pop(tables, (stage, None))
        if stage != s:
            raise ValueError(message)
        total = totals.setdefault(stage, dict(active_s=0, rows=0, cells=0))
        row = dict(tables=tables, updates=updates, worker_usd=worker_usd)
        for k, v in dict(active_s=active, **work).items():
            total[k] += v
            row[k] = prior[k] + v
        result.append(row)
    if endpoints or result[-1]["worker_usd"] != float(cost) or delivered != result[-1]["tables"]:
        raise ValueError(message)
    for s, d, t in zip(totals, dimensions, timings, strict=True):
        w = totals[s]
        if (
            s != d["stage"]
            or s != t["stage"]
            or int(d["cells"]) != w["cells"]
            or int(d["rows"]) != w["rows"]
            or not math.isclose(w["active_s"], float(t["active_s"]))
        ):
            raise ValueError(message)
    return result


def load_arm(root, digest, billing, arm):
    raw = (root / "summary.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest[arm]:
        raise ValueError("wrong comparison input")
    summary = json.loads(raw)
    if (
        summary["curve"] != "COMPLETE"
        or summary["version"] != VERSIONS[arm]
        or summary["tables"] != 1_000_000
        or summary["fits"] + summary["additional"] + summary["equal"] != 1_000_000
    ):
        raise ValueError("unverified development history")
    manifest = summary.pop("files")
    tables = [
        "reference",
        "windows",
        "timings",
        "inventory",
        "dimensions",
        "training",
        "reviews",
        "transfer",
        "requirements",
        "targets",
        "synthetic",
    ]
    data = {n: csv_rows(root, manifest, n) for n in tables}
    check_reference(data["reference"], arm)
    for k in ("timings", "dimensions", "inventory"):
        if [r["stage"] for r in data[k]] != list("ABC"):
            raise ValueError("incomplete stage report")
    if len(data["windows"]) != len(data["reference"]) - 1 or any(
        item["stage"] != point["stage"] or item["end"] != point["stage_tables"]
        for item, point in zip(data["windows"], data["reference"][1:], strict=True)
    ):
        raise ValueError("missing window measurements")
    if len(data["transfer"]) != 9:
        raise ValueError("missing context comparisons")
    jobs = csv_rows(root, manifest, "attempts")
    if arm == "rising":
        data["bounded"] = csv_rows(root, manifest, "bounded")
        if [r["job"] for r in data["bounded"]] != [
            j["job"] for j in jobs if not int(j["exit_code"])
        ]:
            raise ValueError("unmatched bounded target history")
    data["effort"] = effort(
        data["reference"], data["windows"], data["timings"], data["dimensions"], jobs
    )
    data["charges"] = charges(jobs, json.loads(billing.read_bytes()))
    data["summary"] = summary
    return data


def feasibility(costs, ratio, budget, efficiency):
    """What constant model-only utilization would fit at the measured supply rates?"""
    if (
        len(costs) != 3
        or not 0 < efficiency <= 1
        or not 0 < budget < math.inf
        or (ratio is not None and not 0 < ratio < math.inf)
    ):
        raise ValueError("invalid price scenario")
    stages = []
    overhead = 0.0
    for row in costs:
        peak = float(row["at_30_usd"]) * 0.30
        cpu = float(row["supply_floor_usd"])
        extra = float(row["budgeted_worker_usd"]) - float(row["active_usd"])
        if not (0 < peak < math.inf and 0 < cpu < math.inf and 0 <= extra < math.inf):
            raise ValueError("invalid price input")
        stages.append((peak, cpu))
        overhead += extra

    def phase(rate):
        return sum(max(gpu / rate, cpu) for gpu, cpu in stages)

    minimum = None
    if ratio is not None and ratio * (overhead + phase(1)) <= budget:
        left, right = 0.0, 1.0
        for _ in range(60):
            mid = (left + right) / 2
            if ratio * (overhead + phase(mid)) > budget:
                left = mid
            else:
                right = mid
        minimum = right
    return dict(
        budget=budget,
        efficiency=efficiency,
        compute=sum(x for x, _ in stages) / efficiency,
        overlap=phase(efficiency),
        overhead=overhead,
        billed=None if ratio is None else ratio * (overhead + phase(efficiency)),
        break_even=minimum,
    )


def load(control, rising, comparison, first, second):
    seal = json.loads((comparison / "comparison.json").read_bytes())
    d = {
        k: csv_rows(comparison, seal["files"], k)
        for k in ("anchors", "differences", "metrics", "datasets", "overlap", "costs")
    }
    for arm, root, bill in (("control", control, first), ("rising", rising, second)):
        d[arm] = load_arm(root, seal, bill, arm)
        anchors = [r for r in d["anchors"] if r["arm"] == arm]
        if [int(r["tables"]) for r in anchors] != ANCHORS:
            raise ValueError("missing common anchor")
        ref = {r["tables"]: r for r in d[arm]["reference"]}
        for a in anchors:
            q = ref[a["tables"]]
            if (
                a["panel"] != q["panel_sha256"]
                or a["weights"] != q["weights_sha256"]
                or float(a["relative_loss"]) != float(q["relative_loss"])
            ):
                raise ValueError("unmatched checkpoint")
    if (
        len(d["anchors"]) != 16
        or {r["arm"] for r in d["anchors"] if not r["tables"]} != PREVIOUS
        or len({r["panel"] for r in d["anchors"]}) != 1
        or len({r["weights"] for r in d["anchors"] if r["tables"] == "0"}) != 1
        or len(d["datasets"]) != 48
        or len(d["differences"]) != 44
        or len(d["metrics"]) != 75
        or len(d["costs"]) != 6
        or len(d["overlap"]) != 1
    ):
        raise ValueError("incomplete comparison")
    d["scenarios"] = [
        dict(
            arm=arm,
            **feasibility(
                [x for x in d["costs"] if x["arm"] == arm],
                d[arm]["charges"]["ratio"],
                budget,
                efficiency,
            ),
        )
        for arm in VERSIONS
        for budget in (900, 1250)
        for efficiency in (0.30, 0.50)
    ]
    return d


def render(data):
    raw = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    template = (HERE / "comparison.html.in").read_text()
    styles = (HERE.parent / "lesson.css").read_text() + (HERE / "comparison.css").read_text()
    return (
        template.replace("__STYLES__", styles)
        .replace("__SCRIPT__", (HERE / "comparison.js").read_text())
        .replace("__DATA__", raw.replace("<", "\\u003c"))
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("control", "rising", "comparison", "first", "second", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = vars(parser.parse_args())
    out = args.pop("out")
    result = render(load(**args))
    with out.open("x", encoding="utf-8") as target:
        target.write(result)


if __name__ == "__main__":
    main()
