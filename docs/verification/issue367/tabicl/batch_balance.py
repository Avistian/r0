"""Count how much weight binary examples receive in the v2 training objective."""

import argparse
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path

from context_study import read
from encoding_study import save
from mixture367 import blend_schedule, tabicl_specialists, tabicl_train, training_windows
from mixture367 import mixture_schedule as schedules
from official_reference import no_network
from paper_learning import SEEDS
from plan_mixtures import inventory
from scale_cpu import settings

TASKS = ("binary", "multiclass", "regression")


def measure(rows, effective=None):
    if not rows or len(rows) % 4:
        raise ValueError("use complete batches of four")
    tasks = effective if effective is not None else [r["task_type"] for r in rows]
    counts = Counter(tasks)
    if set(counts) != set(TASKS) or len(tasks) != len(rows):
        raise ValueError("expected all three tasks")
    if any(
        r["task_type"] != t and (r["task_type"], t) != ("multiclass", "binary")
        for r, t in zip(rows, tasks, strict=True)
    ):
        raise ValueError("effective task changes predictor routing")
    # Routing and divisors are shared at both scales. No forward pass is needed.
    net = tabicl_train.build(settings("10000", "a"), "cpu")
    steps = Counter()
    histogram = Counter()
    binary_weight = Fraction()
    alone = mixed = 0
    for start in range(0, len(rows), 4):
        group = Counter(tasks[start : start + 4])
        c = 4 - group["regression"]
        if c:
            steps["classification"] += 1
            histogram[f"{group['binary']}/{c}"] += 1
            if group["binary"]:
                if group["multiclass"]:
                    mixed += 1
                else:
                    alone += 1
        steps["regression"] += int(c < 4)
        parts = tabicl_specialists.batches(net, rows, 1 + start // 4, 4)
        if [i for i, _, _ in parts] != list(range(start, start + 4)):
            raise ValueError("changed example order")
        for i, predictor, divisor in parts:
            t = tasks[i]
            classification = t != "regression"
            expected = net.classification if classification else net.regression
            if predictor is not expected or divisor != (c if classification else 4 - c):
                raise ValueError("wrong task routing or normalization")
            if t == "binary":
                binary_weight += Fraction(1, divisor)
    return dict(
        views=counts,
        steps=steps,
        binary_only_steps=alone,
        binary_with_multiclass_steps=mixed,
        binary_share_of_classification_views=counts["binary"]
        / (counts["binary"] + counts["multiclass"]),
        binary_share_of_classification_loss_weight=float(binary_weight / steps["classification"]),
        binary_per_classifier_update=histogram,
    )


def study(root, mix, letter):
    label = f"paper-v2-{mix}-{letter}"
    run = root.parent / label
    if (run / "interrupted").exists():
        run = run / "interrupted"
    plan = read(run / "schedule.json")
    audit = read(run / "audit.json")
    witness = read(root / f"{label}-windows.json")
    spec = audit["spec"]
    rows = plan["training"]
    if (
        plan != audit["schedule"]
        or witness["schedule_sha256"] != schedules.digest(plan)
        or audit["schedule_sha256"] != witness["schedule_sha256"]
        or witness["training_order"] != tabicl_train.training_order(rows)
        or spec["seed"] != SEEDS[letter]
        or spec["batch"] != 4
        or spec["steps"] != 10000
        or spec["separate_tasks"] is not True
        or spec["loss_recipe"] != "v2"
        or {"target_policy", "observation"} & spec.keys()
        or len(training_windows.sources(rows, spec)) != 10000
    ):
        raise ValueError("unexpected source schedule or task policy")
    # Legacy upstream files have space for ten classes even on binary tasks.
    # Use the same context inventory as the source plan. Preserve the actual
    # schedule when calling the optimizer's routing and divisor code.
    if mix == "typed" or mix in blend_schedule.VERSIONS:
        tasks = [r["task_type"] for r in rows]
    else:
        supply = read(Path(__file__).parent / "supply.json")
        if plan["publications"] != supply["published"]:
            raise ValueError("different source inventory")
        records = inventory(root / "window-inventory.jsonl", supply)
        tasks = [records[r["arm"], r["source_sha256"]]["task"] for r in rows]
    result = measure(rows, tasks)
    coverage = witness["coverage"]
    if (
        coverage != audit["training_views"]
        or result["views"] != {t: coverage[t] for t in TASKS}
        or result["steps"] != witness["steps_with_task"]
        or len(rows) != coverage["tables"]
        or len(rows) != 40000
    ):
        raise ValueError("different optimizer exposure from the actual loader")
    return dict(
        schedule_sha256=witness["schedule_sha256"],
        seed=spec["seed"],
        nominal_binary_views=sum(r["task_type"] == "binary" for r in rows),
        **result,
    )


if __name__ == "__main__":
    sys.addaudithook(no_network)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument(
        "--mixes",
        nargs="+",
        choices=("10000", "native45", "history-nine", "typed", *blend_schedule.VERSIONS),
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    save(
        args.out,
        dict(
            diagnostic_only=True,
            split="synthetic training",
            exposures={
                mix: {k: study(args.root, mix, k) for k in SEEDS}
                for mix in args.mixes or ["10000", "native45", "history-nine"]
            },
        ),
    )
