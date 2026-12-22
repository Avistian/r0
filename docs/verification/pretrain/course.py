"""Build the offline main-run planning lesson from the committed aggregate evidence."""

import argparse
import json
from pathlib import Path
from statistics import median

from graph_supply import demand, review_rules
from pretrain import forecast, funding, locks, plan
from rehearsal.next_run import schedule

HERE = Path(__file__).parent


def read(name):
    return json.loads((HERE / name).read_bytes())


def duration(item):
    """Keep booked worker time, host scoring and hypothetical handoff gaps separate."""
    events = read("review-durations.json")
    timings = HERE.parent / "rehearsal/rising/review-time.jsonl"
    trials = list(map(json.loads, timings.read_text().splitlines()))
    full_h, ratios = {}, {}
    for stage in "ABC":
        elapsed = []
        for profile in ("medium", "paper"):
            runs = [
                r["seconds"] for r in trials if r["case"][0] == stage and r["case"][-1] == profile
            ]
            if len(runs) != 3 or min(runs) <= 0:
                raise ValueError("incomplete CPU timing calibration")
            elapsed.append(sum(runs))
        ratios[stage] = elapsed[1] / elapsed[0]
        pair = [r["seconds"] for r in events if r["scope"] == stage]
        if len(pair) != 2 or min(pair) <= 0:
            raise ValueError("missing entry or exit review")
        full_h[stage] = sum(pair) * ratios[stage] / 3600
    fast = median(r["seconds"] for r in events if r["scope"] == "fast") * ratios["A"]
    # The sealed inventories have at least 64 tables per specialist per window.
    # A merged tail cannot add an update. One microbatch can step at most once.
    checks = sum(
        1 + min(s["batches"], s["tables"] // schedule.TARGET) // review_rules.EVERY
        for s in item["stages"]
    )
    active, overhead = item["active_s"], item["overhead_s"]
    return dict(
        worker_h=(active + overhead) / 3600,
        slower_h=forecast.stressed_seconds(active, overhead) / 3600,
        stage_h=[(s["active_s"] + s["overhead_s"]) / 3600 for s in item["stages"]],
        fast_checks=checks,
        full_h=full_h,
        cpu_h=sum(full_h.values()) + checks * fast / 3600,
    )


def candidate(total):
    tag = total // 1_000_000
    item = read(f"plan-{tag}.json")
    width = read(f"width-{tag}.json")
    stages = item["stages"]
    if (
        item["version"] != plan.VERSION
        or item["tables"] != width["tables"]
        or item["tables"] != total
        or item["status"] != "PLAN_ONLY"
        or item["inventory_sha256"] != locks.WINDOWS[total]
        or tuple(item["stage_sha256"]) != locks.SHAPES[total]
        or tuple(s["tables"] for s in stages) != plan.allocation(total)
        or tuple(s["stage"] for s in stages) != tuple("ABC")
        or sum(s["exact"] for s in stages) != plan.EXACT
        or sum(s["flops"] for s in stages) != width["flops"]
        or item["planned_reservations_usd"] != width["original"]["maximum_usd"]
        or abs(item["base_usd"] - width["original"]["base_usd"]) > 1e-6
    ):
        raise ValueError(f"inconsistent plan for {tag}M")
    for s in stages:
        count = s["tables"] - s["exact"]
        work = s["flops"] - (width["exact_old"] if s["stage"] == "C" else 0)
        s["per_second_at_peak"] = count * demand.PEAK / work
        s["prior_supply"] = 1 / forecast.calibrations()[s["stage"]].supply_s
    return dict(plan=item, width=width, duration=duration(item))


def data():
    snapshots = read("offline-rising.json")["reviews"]
    if len({s["sha256"] for s in snapshots}) != 1 or [
        (r["scope"], r["datasets"], r["context_cap"], r["splits"]) for r in snapshots
    ] != [("fast", 9, 2048, 2), ("A", 48, 4096, 2)]:
        raise ValueError("different rehearsal snapshots or scopes")
    ticks = {}
    for stage, limit in zip("ABC", demand.STAGES, strict=True):
        ticks[stage] = dict(
            height=limit,
            peak=schedule.PEAK[stage],
            path=[[*plan.target(stage, t / 100), schedule.rate(stage, t, 100)] for t in range(101)],
        )
    return dict(
        plans=[candidate(total) for total in plan.TOTALS],
        cap=float(funding.LIMIT),
        ticks=ticks,
        cpu=read("supply.json"),
        reviews=snapshots,
    )


def render():
    text = (HERE / "lesson.html.in").read_text()
    encoded = json.dumps(data(), separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    for token, value in {
        "@STYLE@": (HERE / "lesson.css").read_text(),
        "@DATA@": encoded,
        "@SCRIPT@": (HERE / "lesson.js").read_text(),
    }.items():
        if text.count(token) != 1:
            raise ValueError("unexpected template")
        text = text.replace(token, value)
    return text


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    file = parser.parse_args().out
    page = render()
    with file.open("x", encoding="utf-8") as stream:
        stream.write(page)
    print(f"saved {file.name} ({file.stat().st_size} bytes)")
