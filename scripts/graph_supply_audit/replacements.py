"""What would it cost to screen out simple tasks from one synthetic cycle?

Only the existing context flags select positions. Replacement proposals use
a separate 32-bit range beyond the entire campaign. Nothing here changes the
production priors, the out-of-bag test, its reported yield or the learner.
"""

import argparse
import csv
import json
import time
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np
from graph_supply import campaign, graph, observation, plan, source, strata, variable
from graph_supply.demand import context_size

from . import contexts, quality, quality_cycle, report, shortcuts, soak


def address(slot, attempt):
    if not 0 <= slot < 10000 or not 0 <= attempt < variable.LIMIT:
        raise ValueError("invalid diagnostic address")
    seed = campaign.start(campaign.TABLES) + slot * (variable.LIMIT + 1) + attempt
    if seed >= 2**32:
        raise ValueError("diagnostic address exhausted")
    return seed


def decision(record):
    if record["simple"]:
        return "simple"
    if record["two_level"]:
        return "two_level"
    return "retained"


def draw_one(job, width):
    support = context_size(job.rows)
    prepare = source.prepare
    contexts_seen = []

    def capture(x, y, levels, classes, n):
        if n != support or len(levels) != width or classes != job.classes:
            raise ValueError("changed labeled context")
        contexts_seen.append((x[:n].copy(), y[:n].copy(), (np.asarray(levels) > 0).tolist()))
        return prepare(x, y, levels, classes, n)

    with patch.object(source, "prepare", capture):
        item, stats = plan.produce(job, width=width, observe=True)
    stats.update(selection="refused", check_cpu_s=0.0, check_wall_s=0.0)
    if stats["status"] == "refused" and item is None:
        return stats
    if item is None or stats["status"] != "accepted":
        raise ValueError("inconsistent diagnostic proposal")
    soak.check_observation(stats)
    ((x, y, cats),) = contexts_seen
    spec = dict(key=quality_cycle.key(job.slot, job.address), slot=job.slot, support=support)
    cpu = time.process_time()
    start = time.monotonic()
    checks = shortcuts.inspect(x, y, job.classes, cats, **spec)
    stats.update(
        selection=decision(checks),
        check_cpu_s=time.process_time() - cpu,
        check_wall_s=time.monotonic() - start,
        checks=checks,
    )
    if stats["selection"] == "retained":
        # Only after admission. Neither LightGBM nor third-slice results
        # can influence the choice of a replacement proposal.
        stats["signal"] = quality.measure(x, y, job.classes, cats, **spec)
        if decision(stats["signal"]) != "retained":
            raise ValueError("inconsistent shortcut screen")
    return stats


def redraw(row, *, draw=draw_one):
    if decision(row["fresh"]) == "retained":
        return
    slot = row["slot"]
    group, k, tag = strata.role(slot)
    arm = group
    if group == "typed":
        arm = "supplement" if observation.template(slot) else "fresh"
    if (arm, k, tag) != (row["arm"], row["classes"], row["balance"]):
        raise ValueError("inconsistent role")
    for trial in range(variable.LIMIT):
        args = slot, group, k, row["rows"], address(slot, trial)
        job = plan.Match(*args, tag, tag) if tag else plan.Job(*args)
        stats = draw(job, row["width"])
        if stats["status"] == "accepted" and stats.get("mask_group", group) != row["arm"]:
            raise ValueError("different source arm")
        yield dict(stats, replaces=row["address"])
        if stats["selection"] == "retained":
            return
    raise ValueError(f"exhausted diagnostic slot {slot}")


def replace(originals, events):
    chosen = {}
    tries = Counter()
    for r in events:
        slot = r["slot"]
        if slot in chosen or r["address"] != address(slot, tries[slot]):
            raise ValueError("incorrect redraw order")
        tries[slot] += 1
        if r["selection"] == "retained":
            if r["status"] != "accepted" or decision(r["signal"]) != "retained":
                raise ValueError("ineligible replacement")
            chosen[slot] = r
    for row in originals:
        slot = row["slot"]
        if decision(row["fresh"]) == "retained":
            yield row
            continue
        r = chosen.pop(slot, None)
        if r is None or r["replaces"] != row["address"]:
            raise ValueError("expected replacement for flagged slot")
        tries.pop(slot)
        yield dict(row, address=r["address"], fresh=r["signal"])
    if tries or chosen:
        raise ValueError("unexpected redraws")


def cost(accepted, originals, events, *, cpu):
    result = dict(new_proposals=len(events))
    for label in ("refused", "two_level", "simple", "retained"):
        result[label] = sum(e["selection"] == label for e in events)
    if sum(result.values()) != 2 * len(events):
        raise ValueError("unaccounted replacement proposal")
    checks = sum(r["fresh_cpu_s"] for r in originals)
    plus = sum(e["cpu"] + e["check_cpu_s"] for e in events)
    after = accepted.copy()
    for e in events:
        if e["selection"] == "retained":
            after[e["slot"]] = e
    for name, inventory in (("before", accepted), ("after", after)):
        used = [
            (r.get("origin", r["address"]), r.get("part", 0))
            for r in inventory.values()
            if r["group"] != "equal"
        ]
        if len(used) != len(set(used)) or any(not 0 <= p < 4 for _, p in used):
            raise ValueError("non-disjoint graph draw")
        count = len(set(o for o, _ in used))
        result[name + "_graphs"] = count
        result[name + "_additional"] = len(used) - count
        result[name + "_equal"] = len(inventory) - len(used)
    return dict(
        result,
        base_cpu_s=cpu,
        checks_cpu_s=checks,
        redraw_cpu_s=plus,
        extra_cpu_fraction=(checks + plus) / cpu,
    )


def run(folder, trace, out):
    rows = shortcuts.records(folder)
    shortcut_file = folder / "shortcuts.jsonl"
    if json.loads((folder / "receipt.json").read_bytes())["trace"] != contexts.digest(trace):
        raise ValueError("wrong source trace")
    out.mkdir(exist_ok=False, parents=True)
    stream = out / "redraws.jsonl"
    with stream.open("x") as f:
        for i, row in enumerate(rows, 1):
            for r in redraw(row):
                print(json.dumps(r, sort_keys=True, allow_nan=False), file=f, flush=True)
            if i % 500 == 0:
                print(f"stage=redraw visited={i}/10000", flush=True)
    with (out / "receipt.json").open("x") as f:
        json.dump(
            dict(
                trace=contexts.digest(trace),
                shortcuts=contexts.digest(shortcut_file),
                events=contexts.digest(stream),
            ),
            f,
        )


def audit(folder, trace, signal, out):
    stream = out / "redraws.jsonl"
    wanted = dict(
        trace=contexts.digest(trace),
        shortcuts=contexts.digest(folder / "shortcuts.jsonl"),
        events=contexts.digest(stream),
    )
    if wanted != json.loads((out / "receipt.json").read_bytes()):
        raise ValueError("changed replacement inputs")
    with (signal / "signal-receipt.csv").open() as f:
        [origin] = csv.DictReader(f)
    if origin["trace"] != wanted["trace"] or origin["results"] != contexts.digest(
        signal / "signal.jsonl"
    ):
        raise ValueError("wrong control results")
    first = shortcuts.records(folder)
    shortcuts.verify(first, signal)
    initial = list(map(json.loads, (signal / "signal.jsonl").read_bytes().splitlines()))
    events = list(map(json.loads, stream.read_bytes().splitlines()))
    after = list(replace(initial, events))
    accepted = {}
    cpu = 0.0
    for r in soak.stream(trace):
        if r["section"] in ("attempt", "extra-attempt"):
            cpu += r["cpu"]
        if r["section"] == "attempt" and r["status"] == "accepted":
            accepted[r["slot"]] = r
    for row in first:
        a = accepted[row["slot"]]
        if any(a.get(k) != row[k] for k in ("classes", "address", "rows", "width", "balance")):
            raise ValueError("mismatched original")
    for e in events:
        b = accepted[e["slot"]]
        if any(e.get(k) != b.get(k) for k in ("classes", "group", "rows", "width", "balance")):
            raise ValueError("changed demand")
        if e["replaces"] != b["address"]:
            raise ValueError("mismatched replacement")
        if e["status"] == "refused":
            if e["selection"] != "refused" or not e["reason"]:
                raise ValueError("unexplained refusal")
        else:
            soak.check_observation(e)
            if decision(e["checks"]) != e["selection"] or e.get("mask_group") != b.get(
                "mask_group"
            ):
                raise ValueError("incorrect replacement outcome")
    summary = [
        dict(r, population="corrected")
        for r in quality_cycle.summarize(after)
        if r["population"] == "fresh"
    ]
    totals = cost(accepted, first, events, cpu=cpu)
    totals.update(wanted, control=origin["results"])
    report._write(out, "replacement-cost", [totals])
    report._write(out, "replacement-signal", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("shortcuts", "trace", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--upstream", type=Path)
    mode.add_argument("--audit", type=Path)
    args = p.parse_args()
    if args.upstream is not None:
        graph.install(args.upstream)
        run(args.shortcuts, args.trace, args.out)
    else:
        audit(args.shortcuts, args.trace, args.audit, args.out)
