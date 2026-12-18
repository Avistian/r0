"""Separate changes to the training data from changes to the task-specific predictors."""

import argparse
from collections import defaultdict
from pathlib import Path

from context_study import SEEDS, read
from encoding_study import difference, locations, save, summarize
from mixture367 import mixture_schedule as schedules
from mixture367 import tabicl_train as train
from mixture367.tabicl_reference import recipe
from paired_audit import (
    MIXTURE,
    audit_run,
    optimizer_steps,
    samples,
    shared_parameters,
    verify_reports,
)
from panel_study import development

from r0.modules import model


def matched(root, pool, seed, letter):
    """Match the training stream between separate and shared transformer runs."""
    before = recipe(MIXTURE, seed, encoding="equivariant-pairs")
    original, extra = samples(pool, before)
    after = dict(before, schedule_version=4)
    strict = schedules.manifest(pool, after)
    audit = read(root / "replacements.json")[letter]
    if (
        schedules.digest(original) != audit["original"]
        or schedules.digest(strict) != audit["strict"]
        or audit["replaced"] != sum(audit["effective_changes"].values())
        or any(original[k] != strict[k] for k in ("validation", "test", "publications"))
    ):
        raise ValueError("the observed view audit disagrees with training")
    shared = dict(recipe(MIXTURE, seed, schedule_version=4), validation_mix="balanced-v1")
    plan, extra_after = samples(pool, shared)
    separate = dict(shared, separate_tasks=True)
    if (
        {k: v for k, v in plan.items() if k not in ("balanced_validation", "validation_mix")}
        != strict
        or plan["validation_mix"] != shared["validation_mix"]
        or extra_after != extra
        or len(plan["balanced_validation"]) != 96
    ):
        raise ValueError("the balanced monitor changed the training stream")
    return {
        "equivariant-pairs": (before, original),
        "clean": (after, strict),
        "backbone": (shared, plan),
        "specialists": (separate, plan),
    }, extra


def analyze(root, previous, pool):
    controls = read(previous / "reference.json")
    results = defaultdict(dict)
    summary = {}
    for letter, seed in SEEDS.items():
        conditions, extra = matched(root, pool, seed, letter)
        reference = train.build(conditions["equivariant-pairs"][0], "cpu").state_dict()
        for name, (spec, plan) in conditions.items():
            run, _, paths = locations(root, previous, letter, name, 896)
            meta, parameters = audit_run(run, spec, plan)
            initial = train.build(spec, "cpu")
            if name == "clean" and parameters != shared_parameters(spec, reference):
                raise ValueError("data-only comparison changed initial weights")
            reports = verify_reports(paths, meta, extra, controls)
            results[name][letter] = reports
            summary[f"{name}-{letter}"] = dict(
                initial=model.weight_fingerprint(initial),
                weights=meta["fingerprint"],
                schedule=meta["schedule_sha256"],
                parameters=parameters,
                steps_with_task=optimizer_steps(plan),
                **summarize(reports, controls["rows"]),
            )
    contrasts = [
        ("equivariant-pairs", "clean"),
        ("backbone", "clean"),
        ("backbone", "specialists"),
    ]
    comparisons = {
        f"{start}_to_{end}": difference(results, controls["rows"], start, end)
        for start, end in contrasts
    }
    tree = [dict(c, error=c["boosted_tree"]) for c in controls["rows"]]
    return dict(
        diagnostic_only=True,
        steps=896,
        seeds=list(SEEDS.values()),
        tree_including_six_grouped=development(tree, controls["rows"]),
        results=summary,
        comparisons=comparisons,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    save(args.out, analyze(args.root, args.previous, args.pool))
