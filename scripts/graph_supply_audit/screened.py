"""An isolated prospective test of #367 shortcut exclusion on a CPU worker.

All requests use the real inventory, ordinary refusal counter and new
attempt addresses. No ranked pool or second diagnostic address space is
needed. The callbacks are installed only in the dedicated local audit.
"""

import argparse
import json
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
from graph_supply import graph, observation, plan, source
from graph_supply.demand import context_size

from graph_supply_audit import contexts, quality_cycle, replacements, report, shortcuts, soak

VERSION = "support-screen-367-v1"


@contextmanager
def study():
    """Snapshot only the labeled part of a candidate before packing it."""
    prepare = source.prepare
    produce = plan.produce

    def checked(job, **kwargs):
        cpu = time.process_time()
        start = time.monotonic()
        prefix = []

        def observe(x, y, levels, classes, n):
            if n != context_size(job.rows) or classes != job.classes or len(levels) != x.shape[1]:
                raise ValueError("unexpected labeled prefix")
            if classes in (0, 2):
                prefix.append((x[:n].copy(), y[:n].copy(), (np.asarray(levels) > 0).tolist()))
            return prepare(x, y, levels, classes, n)

        with patch.object(source, "prepare", observe):
            item, rec = produce(job, **kwargs)
        rec.update(quality_version=VERSION, raw_status=rec["status"], screen="not_scored")
        if item is not None:
            if rec["status"] != "accepted" or rec["oob"] != "accepted":
                raise ValueError("ineligible source candidate")
            if job.classes in (0, 2):
                ((x, y, kinds),) = prefix
                spec = dict(
                    key=quality_cycle.key(job.slot, job.address), slot=job.slot, support=len(y)
                )
                t = time.monotonic()
                flags = shortcuts.inspect(x, y, job.classes, kinds, **spec)
                rec.update(screen=replacements.decision(flags), shortcut_s=time.monotonic() - t)
                if rec["screen"] != "retained":
                    rec.update(
                        status="refused",
                        reason="screen_" + rec["screen"],
                        confirmation=flags["confirmed"],
                        shuffled=flags["shuffled"],
                    )
                    item = None
        elif rec["status"] != "refused" or not rec.get("reason"):
            raise ValueError("missing refusal")
        rec.update(cpu=time.process_time() - cpu, wall=time.monotonic() - start)
        return item, rec

    # Forked workers inherit these bindings. All other users keep the same prior.
    with patch.object(plan, "produce", checked):
        yield


def outcome(r):
    if r.get("quality_version") != VERSION:
        raise ValueError("unknown screen")
    raw = r["raw_status"]
    stage = r["screen"]
    k = r["classes"]
    if raw == "refused":
        if stage != "not_scored" or r["status"] != "refused" or not r["reason"]:
            raise ValueError("changed original refusal")
        return "raw"
    if raw != "accepted" or r["oob"] != "accepted":
        raise ValueError("unaccounted raw proposal")
    if k not in (0, 2):
        if r["status"] != "accepted" or stage != "not_scored":
            raise ValueError("changed multiclass selection")
        return "retained"
    if not 0 <= r["shortcut_s"] < float("inf"):
        raise ValueError("invalid selection time")
    if stage == "retained" and r["status"] == "accepted":
        return stage
    if (
        stage != ("simple" if k else "two_level")
        or r["status"] != "refused"
        or r.get("reason") != "screen_" + stage
    ):
        raise ValueError("unexpected selection change")
    return stage


def audit(series, trace, out):
    soak.audit(series, trace, out)
    totals = [Counter() for _ in series.cases]
    for r in soak.stream(trace):
        if r["section"] not in ("attempt", "extra-attempt"):
            continue
        soak.check_routing(r)
        row = totals[series.index(r["gid"])]
        row["proposals"] += 1
        key = outcome(r)
        if key == "retained" and r["section"] == "extra-attempt":
            key = "extra"
        row[key] += 1
        row["cpu_s"] += r["cpu"]
        row["worker_s"] += r["wall"]
        row["check_s"] += r.get("shortcut_s", 0)
        if key == "simple":
            row["confirmed"] += r["confirmation"]
            row["null_confirmed"] += r["shuffled"] >= 0.8
        if key in ("two_level", "simple"):
            row["excluded_worker_s"] += r["wall"]
    result = []
    fields = (
        "proposals",
        "raw",
        "simple",
        "confirmed",
        "null_confirmed",
        "two_level",
        "extra",
        "retained",
        "cpu_s",
        "worker_s",
        "excluded_worker_s",
        "check_s",
    )
    for case, row in zip(series.cases, totals, strict=True):
        if (
            row["retained"] != case.count
            or sum(row[k] for k in ("raw", "simple", "two_level", "extra", "retained"))
            != row["proposals"]
        ):
            raise ValueError("incomplete screened window")
        result.append(dict(version=VERSION, seed=case.seed, **{k: row[k] for k in fields}))
    report._write(out, "screened-cost", result)


def run(upstream, out, *, plan_file=None):
    if plan_file is None:
        series = soak.cycle(observation.RECIPE, 2, 96)
    else:
        with plan_file.open() as f:
            series = soak.validate(
                [json.loads(next(f)) for _ in range(3)], 5, 96, recipe=observation.RECIPE
            )
    graph.install(upstream)
    out.mkdir(exist_ok=False, parents=True)
    trace = out / "supply.jsonl.gz"
    with study():
        soak.supply(series, trace)
    audit(series, trace, out)
    with (out / "screened-receipt.json").open("x") as f:
        json.dump(
            dict(
                version=VERSION,
                trace=contexts.digest(trace),
                plan=None if plan_file is None else contexts.digest(plan_file),
            ),
            f,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--upstream", type=Path, required=True)
    p.add_argument("--plan-file", type=Path)
    run(**vars(p.parse_args()))
