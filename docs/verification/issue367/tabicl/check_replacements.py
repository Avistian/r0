"""Verify the stricter synthetic schedules and categorical intervention before training."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from context_study import SEEDS, read
from mixture367 import mixture_schedule as schedules
from mixture367 import nominal, tabicl_train
from mixture367.tabicl_reference import coverage
from paired_audit import specification


def verify_discrete(pool, spec, plan, before):
    observed = {"original": Counter(), "discrete-v1": Counter()}
    converted = Counter()
    changes = Counter()
    active = Counter()
    by_arm = {arm: Counter() for arm in schedules.ARMS}
    for i, record in enumerate(plan["training"]):
        n = schedules.training_context(spec, i // spec["batch"] + 1)
        view, _ = tabicl_train.sample(pool, record, n, spec["queries"])
        original = before["training"][i]
        active[len(view.classes)] += 1
        by_arm[record["arm"]][view.task_type] += 1
        if original != record:
            prior, _ = tabicl_train.sample(pool, original, n, spec["queries"])
            if prior.task_type != view.task_type or len(prior.classes) != len(view.classes):
                raise ValueError(f"changed effective vocabulary at slot {i}")
            changes[record["arm"] + "/" + view.task_type] += 1
        alt = nominal.apply(view, i, "discrete-v1")
        coverage(observed["original"], view)
        coverage(observed["discrete-v1"], alt)
        if (
            view.context_targets != alt.context_targets
            or view.row_ids != alt.row_ids
            or view.classes != alt.classes
            or not np.array_equal(view.tags == 0, alt.tags == 0)
            or len(view.features) != len(alt.features)
        ):
            raise ValueError("unmatched discrete observation")
        for j, (a, b) in enumerate(zip(view.features, alt.features, strict=True)):
            if a == b:
                if not np.array_equal(view.values[:, j], alt.values[:, j]):
                    raise ValueError("changed original values")
                continue
            if (a.kind, b.kind) != ("continuous", "categorical"):
                raise ValueError("unexpected conversion")
            present = view.tags[:n, j] == 1
            x = view.values[:n, j][present]
            y = alt.values[:n, j][present]
            distinct = len(np.unique(x))
            if not (2 <= distinct <= min(16, len(x) // 4)) or not (
                distinct == len(np.unique(y)) == len(set(zip(x, y, strict=True)))
            ):
                raise ValueError("conversion lost context information")
            converted[distinct] += 1
        if not (i + 1) % 512:
            print(f"seed={spec['seed']} checked={i + 1}", flush=True)
    return dict(
        coverage=observed,
        converted=converted,
        active_classes=active,
        by_arm=by_arm,
        effective_changes=changes,
    )


def check(pool, root):
    candidates = read(root / "candidates.json")
    if schedules.digest(candidates) != read(root / "aliases.json")["suspect_ids_sha256"]:
        raise ValueError("different independent audit")
    report = {}
    for letter, seed in SEEDS.items():
        spec = dict(specification(seed, "equivariant-pairs", 896), schedule_version=4)
        before = read(root / f"support-{letter}" / "schedule.json")
        current = schedules.manifest(pool, spec)
        if any(before[k] != current[k] for k in ("publications", "validation", "test")):
            raise ValueError("unexpected evaluation split")
        replacements = Counter()
        for a, b in zip(before["training"], current["training"], strict=True):
            if (a["arm"], a["task_type"]) != (b["arm"], b["task_type"]):
                raise ValueError("changed source or task")
            if b["identity"] in candidates or (a["identity"] in candidates) != (a != b):
                raise ValueError("unnecessary replacement or surviving alias")
            if a != b:
                replacements[a["arm"] + "/" + a["task_type"]] += 1
        plan = dict(current, observation="discrete-v1")
        report[letter] = dict(
            seed=seed,
            original=schedules.digest(before),
            strict=schedules.digest(current),
            discrete=schedules.digest(plan),
            total=len(current["training"]),
            replaced=sum(replacements.values()),
            changes=replacements,
            rejected=Counter(r["reason"] for r in current["rejected"]),
            **verify_discrete(pool, spec, plan, before),
        )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    result = check(args.pool, args.root)
    with (args.root / "replacements.json").open("x") as stream:
        print(json.dumps(result, indent=2, allow_nan=False), file=stream)
