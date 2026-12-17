"""Count distinct physical training sources that survive four-window screening."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import sklearn
from encoding_study import save
from mixture367 import mixture_schedule as schedules
from mixture367 import modal_reference, tabicl_filter


def signal(results, arm, rows, publication):
    header = dict(
        arm=arm,
        sklearn=sklearn.__version__,
        source=hashlib.sha256(Path(tabicl_filter.__file__).read_bytes()).hexdigest(),
        publication=publication,
        inventory=schedules.digest(rows),
    )
    table = results / (arm + ".jsonl")
    with table.open() as stream:
        if json.loads(next(stream)) != header:
            raise ValueError("different ExtraTrees inputs or implementation")
        for r, item in zip(rows, map(json.loads, stream), strict=True):
            wins = item["wins"]
            accepted = wins is not None and 190 <= wins <= 200
            if r["identity"] != item["identity"] or accepted != item["accepted"]:
                raise ValueError("inconsistent ExtraTrees record")
            yield accepted


def inspect(pool, results, log):
    pools, publications = schedules.read_pools(pool)
    plans = schedules.eligible(pools, "shared", range(86, 94))
    spec = modal_reference.spec("v2-10000-a")
    totals = {}
    seen = {k: set() for k in ("physical", "screened", "both")}
    for arm, rows in plans.items():
        stats = Counter()
        tasks = Counter()
        reasons = Counter()
        accepted = signal(results, arm, rows, publications[arm])
        for pos, (row, passed) in enumerate(zip(rows, accepted, strict=True), 1):
            source = row["source_sha256"]
            seen["physical"].add(source)
            reason = schedules.training_screen(pool, row, spec)
            stats["physical"] += 1
            stats["signal"] += int(passed)
            if reason:
                reasons[reason] += 1
                task = None
            else:
                count = schedules.class_count(pool, row)
                task = "regression" if count == 0 else "binary" if count == 2 else "multiclass"
                tasks[task] += 1
                stats["screened"] += 1
                seen["screened"].add(source)
                if passed:
                    stats["both"] += 1
                    seen["both"].add(source)
            record = dict(arm=arm, source=source, task=task, screen=reason, signal=passed)
            print(json.dumps(record, sort_keys=True), file=log)
            if pos % 500 == 0 or pos == len(rows):
                print(
                    f"arm={arm} checked={pos}/{len(rows)} screened={stats['screened']}", flush=True
                )
        totals[arm] = dict(counts=stats, tasks=tasks, rejection_reasons=reasons)
    return dict(
        diagnostic_only=True,
        published=publications,
        screen=spec["support_screen"],
        distinct={k: len(v) for k, v in seen.items()},
        per_arm=totals,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--filters", type=Path, required=True)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with args.inventory.open("x") as stream:
        data = inspect(args.pool, args.filters, stream)
    data["inventory_sha256"] = hashlib.sha256(args.inventory.read_bytes()).hexdigest()
    save(args.out, data)
