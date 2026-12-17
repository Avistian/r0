"""Count independent training sources for prespecified, fixed-budget pilot contrasts."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from context_study import read
from encoding_study import save
from mixture367 import mixture_schedule as schedules
from mixture367 import modal_reference, training_windows
from mixture367.tabicl_reference import summarize
from paired_audit import optimizer_steps

DRAWS = {
    "10000": {"native": 2500, "history": 2500, "nine-wide": 2500, "equal-weight": 2500},
    "native45": {"native": 4500, "history": 2500, "nine-wide": 2500, "equal-weight": 500},
    "history-nine": {"history": 5000, "nine-wide": 5000},
}


def inventory(index, supply):
    if hashlib.sha256(index.read_bytes()).hexdigest() != supply["inventory_sha256"]:
        raise ValueError("changed source inventory")
    with index.open() as stream:
        return {(r["arm"], r["source"]): r for r in map(json.loads, stream) if r["screen"] is None}


def describe(plan, spec, target, records, baseline):
    report = summarize(plan, spec)
    rows = training_windows.sources(plan["training"], spec)
    draws = Counter(r["arm"] for r in rows)
    held = ("validation", "balanced_validation", "test")
    if (
        draws != target
        or report["queries"] != 10_240_000
        or report["context_rows"] != 30_720_000
        or any(plan[k] != baseline[k] for k in held)
        or any(r["block"] not in range(86, 94) for r in rows)
    ):
        raise ValueError("wrong shares, row budget or evaluation split")
    tasks = [records[r["arm"], r["source_sha256"]] for r in rows]
    return dict(
        schedule=report["schedule_sha256"],
        by_arm=draws,
        tasks=Counter(r["task"] for r in tasks),
        passes_tree_screen=sum(r["signal"] for r in tasks),
        columns=sum(r["active"] for r in rows),
        above_256=report["wide_above_256"] // 4,
        steps_with_task=optimizer_steps(plan),
    )


def compare(pool, letter, records, supply, control):
    given = read(control / "schedule.json")
    original = modal_reference.spec(f"v2-10000-{letter}")
    if (
        read(control / "audit.json")["spec"] != original
        or given["publications"] != supply["published"]
        or supply["screen"] != original["support_screen"]
    ):
        raise ValueError("unexpected control run or training data")
    sources = {}
    payloads = {}
    plans = {}
    overlaps = {}
    for key, counts in DRAWS.items():
        spec = modal_reference.spec(f"v2-{key}-{letter}")
        if spec != dict(original, mixture=spec["mixture"]):
            raise ValueError("training recipe changed")
        print(f"seed={letter} condition={key}", flush=True)
        plan = schedules.manifest(pool, spec, progress=True)
        if key == "10000" and plan != given:
            raise ValueError("different control schedule")
        plans[key] = describe(plan, spec, counts, records, given)
        sources[key] = {r["source_sha256"] for r in plan["training"]}
        payloads[key] = {r["sha256"] for r in plan["training"]}
        for earlier in plans:
            if key != earlier:
                overlaps[f"{earlier} vs {key}"] = dict(
                    physical=len(sources[key] & sources[earlier]),
                    same_payload=len(payloads[key] & payloads[earlier]),
                )
    return dict(
        diagnostic_only=True,
        seed=original["seed"],
        balanced_validation=schedules.digest(given["balanced_validation"]),
        training_views=original["steps"] * original["batch"],
        schedules=plans,
        overlap=overlaps,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--supply", type=Path, required=True)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--letter", choices=("a", "b"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    summary = read(args.supply)
    records = inventory(args.inventory, summary)
    save(args.out, compare(args.pool, args.letter, records, summary, args.control))
