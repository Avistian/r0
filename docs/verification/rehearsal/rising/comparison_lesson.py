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

import decision_view
import exposure_view
import length_view
import queue_costs
import released_view
from stage_prices import ceiling, coverage, feasibility, reweight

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


def service(timing, demand, costs, saved):
    """Optimistic ceiling if the same rejected proposals cost less CPU time."""
    message = "inconsistent supply scenario"
    n = int(timing["tables"])
    workers = int(timing["workers"])
    learner = float(timing["learner_tps"])
    demand30 = float(demand["mfu30_tps"])
    cpu = refused = 0.0
    accepted = 0
    for row in costs:
        whole, rejected = float(row["cpu_s"]), float(row["refused_cpu_s"])
        if not 0 <= rejected <= whole < math.inf or int(row["accepted"]) < 0:
            raise ValueError(message)
        cpu += whole
        refused += rejected
        accepted += int(row["accepted"])
    if (
        not 0 <= saved <= 1
        or not 1 <= workers <= 64
        or not 0 < n == accepted == int(demand["measured"])
        or cpu <= refused
        or not 0 < learner < math.inf
        or not 0 < demand30 < math.inf
        or not math.isclose(n * workers / cpu, float(timing["capacity_tps"]))
        or not math.isclose(demand30 * 5 / 3, float(demand["mfu50_tps"]))
    ):
        raise ValueError(message)
    capacity = n * workers / (cpu - saved * refused)
    return dict(
        saved=saved,
        refusal_share=refused / cpu,
        capacity=capacity,
        wait_floor=max(0, 1 - capacity / learner),
        supply_mfu=min(1.0, 0.3 * capacity / demand30),
        demand30=demand30,
        demand50=float(demand["mfu50_tps"]),
    )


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
        "synthetic_sizes",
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
    producers = csv_rows(root, manifest, "producers")
    data["supply"] = []
    for timing, demand in zip(data["timings"], data["requirements"], strict=True):
        stage = timing["stage"]
        if demand["stage"] != stage:
            raise ValueError("unmatched supply stage")
        costs = [row for row in producers if row["stage"] == stage]
        for saved in (0, 0.25, 0.5, 0.75, 1):
            data["supply"].append(dict(stage=stage, **service(timing, demand, costs, saved)))
    jobs = csv_rows(root, manifest, "attempts")
    last = jobs[-1]
    if last["stage"] != "C" or int(last["exit_code"]):
        raise ValueError("missing final call")
    data["final_call"] = {k: last[k] for k in ("timeout", "worker_seconds")}
    mix = exposure_view.Census()
    data["roles"], data["hosts"], data["exposure"] = queue_costs.recount(
        root.parent,
        jobs,
        csv_rows(root, manifest, "segments"),
        producers,
        data["windows"],
        data["timings"],
        mix=mix,
    )
    data["exposure_by_task"] = mix.read(data["inventory"], data["dimensions"])
    if arm == "rising":
        data["phases"] = queue_costs.ramp_phases(
            data["hosts"], data["windows"], int(data["timings"][0]["workers"])
        )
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


def campaign_costs(first, second, stop1, stop2, stop3):
    """The two independent debit limits include all attempts, even when no weights survived."""
    error = "invalid campaign charges"
    seen = set()
    totals = []
    for i, bill in enumerate((first, second, stop1, stop2, stop3)):
        names = set(bill["posted_usd"]) - {"staging"}
        amounts = [Decimal(v) for v in bill["posted_usd"].values()]
        held = Decimal(bill["reserved_usd"])
        if (
            bill["status"] != "NOT_SETTLED"
            or names & seen
            or not held.is_finite()
            or held <= 0
            or any(not x.is_finite() or x < 0 for x in amounts)
            or sum(amounts) != Decimal(bill["total"])
        ):
            raise ValueError(error)
        if i >= 2:
            suffix = ("", "-v2", "-v3")[i - 2]
            expected = "5.96099464" if i == 4 else "6.04559264"
            if held != Decimal(expected) or names != {
                "rise-a-010" + suffix,
                "rise-a-130" + suffix,
            }:
                raise ValueError(error)
        seen.update(names)
        totals.append((held, sum(amounts)))
    result = {}
    for arm, cap, entries in (("control", 75, totals[:1]), ("rising", 150, totals[1:])):
        reserved = sum(x for x, _ in entries)
        if reserved > cap:
            raise ValueError(error)
        result[arm] = dict(
            cap=cap,
            reserved=float(reserved),
            posted=float(sum(x for _, x in entries)),
            stopped=float(sum(x for _, x in entries[1:])),
        )
    return result


def load(control, rising, comparison, first, second, stop1, stop2, stop3):
    seal = json.loads((comparison / "comparison.json").read_bytes())
    d = {
        k: csv_rows(comparison, seal["files"], k)
        for k in ("anchors", "differences", "metrics", "datasets", "overlap", "costs")
    }
    d["campaign"] = campaign_costs(
        *(json.loads(b.read_bytes()) for b in (first, second, stop1, stop2, stop3))
    )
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
    costs = {a: [x for x in d["costs"] if x["arm"] == a] for a in VERSIONS}
    d["allocations"] = [
        dict(
            arm=arm,
            allocation=source,
            **reweight(rows, [int(c["target"]) for c in other], d[arm]["charges"]["ratio"]),
        )
        for arm, rows in costs.items()
        for source, other in costs.items()
    ]
    d["ceilings"] = {
        a: {b: ceiling(rows, d[a]["charges"]["ratio"], b) for b in (900, 1250)}
        for a, rows in costs.items()
    }
    d["coverage"] = {
        a: coverage(rows, d[a]["dimensions"], d[a]["charges"]["ratio"]) for a, rows in costs.items()
    }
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
    d["decisions"] = decision_view.measure(d, control.parent, rising.parent)
    return d


def render(data, historical=None, lengths=None, capacity=None, contexts=None, review_timings=None):
    upgrade = ""
    if capacity is not None:
        import model_view

        upgrade, rates = model_view.section(data, capacity)
        data = dict(data, larger_coverage=rates)
    if review_timings is not None:
        import model_view

        upgrade += model_view.review_timing(data, review_timings)
    scaled = length_view.section(data, lengths) if lengths is not None else ""
    if contexts is not None:
        scaled = length_view.all_datasets(data, contexts) + scaled
    panel = released_view.section(data, historical) if historical is not None else ""
    decisions = decision_view.section(data["decisions"]) if "decisions" in data else ""
    delayed = ""
    if "delayed" in data:
        delayed = (HERE / "ramp.html.in").read_text()
    raw = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    template = (HERE / "comparison.html.in").read_text()
    styles = (HERE.parent / "lesson.css").read_text() + (HERE / "comparison.css").read_text()
    return (
        template.replace("__STYLES__", styles)
        .replace("__DECISIONS__", decisions)
        .replace("__EXPOSURE__", exposure_view.section(data))
        .replace("__HISTORICAL__", panel)
        .replace("__LENGTHS__", scaled)
        .replace("__UPGRADE__", upgrade)
        .replace("__DELAYED__", delayed)
        .replace(
            "__NEXT_LINK__",
            '<a href="#next">Explore slower ramps with separate CPU reviews.</a>'
            if delayed
            else "",
        )
        .replace("__DELAYED_JS__", (HERE / "ramp.js").read_text())
        .replace("__COVERAGE__", (HERE / "allocation.html.in").read_text())
        .replace("__BUDGET__", (HERE / "allocation.js").read_text())
        .replace("__SCRIPT__", (HERE / "comparison.js").read_text())
        .replace("__PROBE__", (HERE / "probe_view.js").read_text())
        .replace("__PRODUCERS__", (HERE / "producer_view.js").read_text())
        .replace("__DATA__", raw.replace("<", "\\u003c"))
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in (
        "control",
        "rising",
        "comparison",
        "first",
        "second",
        "stop1",
        "stop2",
        "stop3",
        "out",
    ):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--historical", type=Path)
    parser.add_argument("--lengths", type=Path)
    parser.add_argument("--contexts", type=Path)
    parser.add_argument("--review-timings", type=Path)
    parser.add_argument("--ramp-out", type=Path)
    parser.add_argument("--capacity", nargs=2, type=Path)
    args = vars(parser.parse_args())
    history = args.pop("historical")
    lengths = args.pop("lengths")
    contexts = args.pop("contexts")
    timings = args.pop("review_timings")
    capacity = args.pop("capacity")
    out = args.pop("out")
    scenario = args.pop("ramp_out")
    data = load(**args)
    packets = [json.loads(path.read_bytes()) for path in capacity] if capacity else None
    if scenario:
        import ramp_inputs

        roots = [args[k].parent for k in ("control", "rising")]
        data["delayed"] = ramp_inputs.generate(data, packets, roots, scenario)
    result = render(
        data,
        json.loads(history.read_bytes()) if history else None,
        json.loads(lengths.read_bytes()) if lengths else None,
        packets,
        json.loads(contexts.read_bytes()) if contexts else None,
        [json.loads(row) for row in timings.read_text().splitlines()] if timings else None,
    )
    with out.open("x", encoding="utf-8") as target:
        target.write(result)


if __name__ == "__main__":
    main()
