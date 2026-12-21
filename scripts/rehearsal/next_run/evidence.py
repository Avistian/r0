"""Reconcile disposable trials. No diagnostic receipt becomes pretraining credit."""

import argparse
import hashlib
import json
import math
import re
import subprocess
from bisect import bisect_right
from collections import Counter
from pathlib import Path

from rehearsal import audit, budget, content, runtime, timings

from . import curriculum, funding, launch, measure, policy, retain, schedule


def identity(records):
    """Match complete raw inputs even when ready-first execution changes delivery order."""
    ordered = [r["input_sha256"] for r in records]
    return dict(
        input_set=curriculum.digest(sorted(ordered)),
        input_order=curriculum.digest(ordered),
        feature_set=curriculum.digest(sorted(x for r in records for x in r["features"])),
    )


def reconcile(series, accepted, records, *, stage="A"):
    """Check each actual accumulation window, including the last partial one per head."""
    goals = Counter(bool(a["classes"]) for a in accepted.values())
    applied, pending, updates = Counter(), Counter(), Counter()
    seen, groups, features = set(), set(), set()
    rows, widths, counts = Counter(), Counter(), Counter()
    fills = 0
    if len(records) != len(series.groups) or len(accepted) != series.total:
        raise ValueError("incomplete diagnostic delivery")
    for pos, r in enumerate(records):
        gid = r["gid"]
        if not 0 <= gid < len(records) or gid in groups:
            raise ValueError("unexpected diagnostic group")
        groups.add(gid)
        g = series.groups[gid]
        n, head = len(g.slots), r["classification"]
        phase = bisect_right(series.limits, pos)
        keys = r["features"]
        if (
            r["phase"] != phase
            or bisect_right(series.limits, gid) != phase
            or (r["rows"], r["width"], tuple(r["slots"])) != (g.rows, g.width, g.slots)
            or not r["pinned"]
            or not math.isfinite(r["loss"])
            or not 0 < r["peak_gib"] <= 72
            or not (n == r["count"] == len(r["addresses"]) == len(set(keys)) == len(keys))
            or not features.isdisjoint(keys)
            or not all(re.fullmatch(r"[a-f0-9]{64}", s) for s in (*keys, r["input_sha256"]))
        ):
            raise ValueError("inconsistent diagnostic batch")
        features.update(keys)
        for addr, slot in zip(r["addresses"], g.slots, strict=True):
            info = accepted.get(addr)
            if (
                not info
                or addr in seen
                or info["gid"] != gid
                or info["slot"] != slot
                or bool(info["classes"]) != head
            ):
                raise ValueError("unexpected diagnostic origin")
            seen.add(addr)
        counts[phase] += n
        rows[phase] += n * g.rows
        widths[phase] += n * g.width
        fills += int(r["peak_gib"] >= 65)
        pending[head] += n
        window = pending[head]
        step = window >= schedule.TARGET or applied[head] + window == goals[head]
        rate = None
        if step:
            updates[head] += 1
            applied[head] += window
            pending[head] = 0
            rate = schedule.rate(stage, applied[head], goals[head])
        if (
            r["stepped"] != step
            or r["window"] != window
            or r["learning_rate"] != rate
            or r["optimizer_step"] != updates[head]
            or r["applied"] != applied.total()
            or (step and (r["grad_norm"] is None or not math.isfinite(r["grad_norm"])))
            or (not step and r["grad_norm"] is not None)
        ):
            raise ValueError("inconsistent diagnostic optimizer")
    if applied != goals or seen != accepted.keys() or len(features) != series.total:
        raise ValueError("missing diagnostic evidence")
    return dict(
        classification=applied[True],
        regression=applied[False],
        updates=updates.total(),
        phase_rows=[rows[k] / counts[k] for k in range(3)],
        phase_width=[widths[k] / counts[k] for k in range(3)],
        mean_rows=rows.total() / series.total,
        mean_width=widths.total() / series.total,
        fill=fills / len(records),
    )


def _tails(directory, records, files):
    batches = [r for r in records if not r["classification"]]
    if not batches or any(r["query_stats"] for r in records if r["classification"]):
        raise ValueError("missing or misplaced target diagnostics")
    top = max(batches, key=lambda x: x["query_stats"]["max_abs_z"])
    peak = top["query_stats"]["max_abs_z"]
    bounded = sum(r["query_stats"]["bounded_tables"] for r in batches)
    if bounded:
        if not {"tail.json", retain.FILE}.issubset(files):
            raise ValueError("missing original target")
        info = json.loads((directory / "tail.json").read_bytes())
        sample = retain.restore(directory, info)
        if (
            info["batch_sha256"] != top["input_sha256"]
            or info["max_abs_z"] != peak
            or sample.records[0]["address"] != top["query_stats"]["max_address"]
        ):
            raise ValueError("wrong original target")
    elif {"tail.json", retain.FILE}.intersection(files):
        raise ValueError("surplus target evidence")
    stats = [r["query_stats"] for r in batches]
    aggregate = {k: sum(r[k] for r in stats) for k in ("bounded_queries", "queries", "over_1k")}
    return dict(bounded_tables=bounded, max_abs_z=peak, **aggregate)


def live(directory, p, files):
    series = policy.trial(p["mode"])
    accepted, refused, extra, records, hosts, detail = audit.trace(
        directory / "trace.jsonl.gz", series
    )
    timings.dispatch(dict(start=0, stage=p["stage"], detail=detail))
    audit.once(set(), accepted)
    result = reconcile(series, accepted, records, stage=p["stage"])
    metrics = json.loads((directory / "metrics.json").read_bytes())
    summary = runtime.metrics(records, series)
    counts = content.count(accepted.values())
    if (
        not hosts
        or summary != metrics["training"]
        or any(json.loads(json.dumps(v)) != metrics[k] for k, v in counts.items())
        or refused.total() != metrics["feeder"]["outcomes"].get("refused", 0)
        or counts["equal"] * 200 != (series.total * 13 if p["stage"] == "A" else 0)
        or counts["additional"] + counts["fits"] + counts["equal"] != series.total
    ):
        raise ValueError("inconsistent diagnostic totals")
    return dict(
        **result,
        **identity(records),
        **counts,
        **audit.hardware(records, summary["flops"]),
        **_tails(directory, records, files),
        refused=refused.total(),
        extra=dict(extra),
        pretraining_credit=0,
    )


def capacity(directory, mode):
    rows = [
        json.loads(line) for line in (directory / "observation.jsonl").read_bytes().splitlines()
    ]
    detail = [r for r in rows if r["section"] in ("device", "dispatch")]
    timings.dispatch(dict(start=1, detail=detail))
    checks = [r for r in rows if r["section"] == "qualification"]
    measure.checked(checks)
    end = measure.checked_timing(rows) if mode == "sweep" else {}
    return dict(
        cases=len(checks),
        filled=sum(r["fill"] for r in checks),
        max_allocated_gib=max(r["peak_gib"] for r in checks),
        pretraining_credit=0,
        **end,
    )


def verify(directory, row):
    p = row["packet"]
    policy.validate(p)
    result = json.loads((directory / "result.json").read_bytes())
    files = result["files"]
    if (
        directory.name != p["job"]
        or row != json.loads((directory / "reservation.json").read_bytes())
        or result["exit_code"]
        or result["app"] != json.loads((directory / "app.json").read_bytes())["id"]
        or result["call"] != json.loads((directory / "call.json").read_bytes())["id"]
        or not 0 < result["seconds"] <= p["timeout"]
        or not files
        or files.keys() - launch.FILES
    ):
        raise ValueError("incomplete or different diagnostic invocation")
    for name, sha in files.items():
        if hashlib.sha256((directory / name).read_bytes()).hexdigest() != sha:
            raise ValueError("changed diagnostic evidence")
    archive = subprocess.check_output(["git", "archive", p["revision"], *launch.PAYLOAD])
    if hashlib.sha256(archive).hexdigest() != p["archive"]:
        raise ValueError("unreproducible diagnostic archive")
    if p["mode"] in policy.LIVE:
        if not {"trace.jsonl.gz", "metrics.json"}.issubset(files):
            raise ValueError("missing live evidence")
        launch.qualified(directory.parent, p["revision"])
        outcome = live(directory, p, files)
    elif set(files) == {"observation.jsonl"}:
        outcome = capacity(directory, p["mode"])
    else:
        raise ValueError("missing capacity evidence")
    return dict(job=p["job"], worker_s=result["seconds"], reserved_usd=row["usd"], **outcome)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--ledgers", required=True, type=Path)
    parser.add_argument("--job", required=True)
    args = parser.parse_args()
    _, checks = funding.history((args.ledgers / budget.LEDGER).read_bytes())
    if args.job not in checks:
        raise ValueError("unrecognized check")
    report = verify(args.root / args.job, checks[args.job])
    print(json.dumps(report, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
