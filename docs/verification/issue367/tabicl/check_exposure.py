"""Count the examples the two optimizers actually see in a mixed training schedule."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean, median

import numpy as np
from context_study import read
from mixture367 import mixture_schedule as schedules
from mixture367.nominal import training_view
from mixture367.tabicl_reference import coverage
from mixture367.tabicl_train import sample, training_order
from paired_audit import optimizer_steps


def audit(pool, run):
    plan = read(run / "schedule.json")
    events = list(map(json.loads, (run / "metrics.jsonl").read_text().splitlines()))
    size = plan["batch"]
    end = events[-1]["step"]
    if (
        events[0]["step"] != 0
        or end * size != len(plan["training"])
        or events[-1]["tables"] != end * size
        or events[-1]["query_targets"] != end * size * plan["queries"]
    ):
        raise ValueError("incomplete curve")
    seen = {
        row["source_sha256"]
        for split in ("balanced_validation", "validation", "test")
        for row in plan.get(split, [])
    }
    source = defaultdict(Counter)
    labels = Counter()
    types = Counter()
    typed = Counter()
    observed = Counter()
    by_step = {r["step"]: r for r in events}
    freq = defaultdict(list)
    context_rows = 0
    values = Counter()
    spreads = []
    ratios = []
    big = 0
    n = 0
    for j, r in enumerate(plan["training"], 1):
        step = 1 + (j - 1) // size
        context = schedules.training_context(plan, step)
        if r["source_sha256"] in seen or r["block"] not in range(86, 94):
            raise ValueError("duplicate or held source")
        seen.add(r["source_sha256"])
        x, y = sample(pool, r, context, plan["queries"])
        x, y = training_view(x, y, j - 1, plan)
        if x.context_count != context or len(y) != plan["queries"]:
            raise ValueError("unexpected training view")
        n += 1
        context_rows += context
        task = x.task_type
        coverage(observed, x)
        types[task] += 1
        source[r["arm"]][task] += 1
        typed["tables"] += 1
        typed["categorical"] += int(any(f.kind == "categorical" for f in x.features))
        typed["missing"] += int(np.any(x.tags == 0))
        typed["wide"] += int(len(x.features) > 100)
        if x.classes:
            labels[len(x.classes)] += 1
            if set(y) - set(x.classes):
                raise ValueError("target outside the predeclared vocabulary")
            counts = Counter(x.context_targets)
            if task == "binary":
                freq["binary_positive_fraction"].append(counts[x.classes[1]] / context)
            freq["largest_class_fraction"].append(max(counts.values()) / context)
            values["cross_entropy"] += 1
        else:
            values["pinball_per_quantile"] += 1
            targets = np.asarray(x.context_targets, dtype=np.float64)
            sd = targets.std()
            if not np.isfinite(sd) or sd == 0:
                raise ValueError("invalid regression scale")
            spreads.append(float(sd))
            z = (np.array(y) - targets.mean()) / sd
            ratios.append(float(np.abs(z).max()))
            big += int(np.any(np.abs(z) > 10))
        if not j % size and step in by_step:
            if dict(values) != by_step[step]["training_counts"]:
                raise ValueError("optimizer log and observed task counts differ")
            values.clear()
        if not j % 512:
            print(f"observed={j}/{len(plan['training'])} effective={dict(types)}", flush=True)
    if "target_policy" in plan or (run / "audit.json").exists():
        audit = read(run / "audit.json")
        if schedules.digest(plan) != audit["schedule_sha256"]:
            raise ValueError("the training schedule differs from the preflight")
        if "training_views" in audit and dict(observed) != audit["training_views"]:
            raise ValueError("the observed training inputs differ from the preflight")
        if "target_policy" in plan and "training_views" not in audit:
            raise ValueError("missing target transformation counts")
    return dict(
        training_order=training_order(plan["training"]),
        schedule_sha256=schedules.digest(plan),
        steps=end,
        steps_with_task=optimizer_steps(plan),
        tables=n,
        effective_tasks=types,
        context_rows=context_rows,
        queries=n * plan["queries"],
        by_source=source,
        classifier_vocabulary=labels,
        typed=typed,
        regression=dict(
            median_context_std=median(spreads),
            median_max_standardized_query=median(ratios),
            any_query_beyond_10_std=big,
        ),
        classification={k: dict(mean=fmean(v), median=median(v)) for k, v in freq.items()},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.pool, args.run)
    with args.out.open("x") as stream:
        print(json.dumps(result, indent=2, allow_nan=False), file=stream)
    print(result["effective_tasks"], result["steps_with_task"])
