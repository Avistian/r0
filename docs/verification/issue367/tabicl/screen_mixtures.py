"""Two prespecified paired source comparisons on the local development split."""

import argparse
from pathlib import Path

import numpy as np
from compare_reference import digest, estimate, matched, official
from context_study import read
from encoding_study import SLICES, save, skill
from mixture367 import modal_reference
from paper_learning import SEEDS
from plan_mixtures import DRAWS
from scale_learning import tag
from screen_readiness import evaluate

DOC = Path(__file__).parent
STEPS = (2500, 5000, 7500, 10000)


def verify_inputs(root, key, letter, plan):
    condition = f"v2-{key}-{letter}"
    settings = modal_reference.spec(condition)
    control = modal_reference.spec(f"v2-10000-{letter}")
    label = f"paper-{condition}"
    inputs = read(root / f"{label}-windows.json")
    expected = plan["schedules"][key]
    coverage = inputs["coverage"]
    report = read(root / f"{label}-learning-10000.json")
    counts = expected["tasks"]
    if (
        settings != dict(control, mixture=settings["mixture"])
        or settings["seed"] != plan["seed"]
        or inputs["seed"] != plan["seed"]
        or inputs["physical"] != 10000
        or inputs["by_arm"] != DRAWS[key]
        or expected["by_arm"] != inputs["by_arm"]
        or expected["schedule"] != inputs["schedule_sha256"]
        or inputs["steps_with_task"] != expected["steps_with_task"]
        or plan["training_views"] != coverage["tables"]
        or coverage["tables"] != 40000
        or coverage["context_rows"] != 30720000
        or coverage["queries"] != 10240000
        or coverage["features"] != 4 * expected["columns"]
        or sum(counts.values()) != 10000
        or any(coverage[t] != count * 4 for t, count in counts.items())
        or report["condition"] != condition
        or report["steps"] != report["total_steps"]
        or report["total_steps"] != STEPS[-1]
        or report["schedule_sha256"] != expected["schedule"]
        or report["balanced_validation_sha256"] != plan["balanced_validation"]
        or report["seed"] != plan["seed"]
        or not report["diagnostic_only"]
    ):
        raise ValueError(f"{condition} did not match the fixed schedule")
    return settings, report, inputs


def values(root, key, reference, raw, files, starts):
    scores = {step: [] for step in STEPS}
    mix = {}
    for letter, seed in SEEDS.items():
        plan_file = DOC / f"mixture-plans-{letter}.json"
        plan = read(plan_file)
        if plan["seed"] != seed or not plan["diagnostic_only"]:
            raise ValueError("unexpected source plan")
        files[plan_file.name] = digest(plan_file)
        spec, report, inputs = verify_inputs(root, key, letter, plan)
        condition = report["condition"]
        if starts.setdefault(letter, report["initial"]) != report["initial"]:
            raise ValueError("changed initialization")
        exports = [r for r in report["reservations"] if r["planned"]]
        if tuple(e["end"] for e in exports) != STEPS or len(
            {e["fingerprint"] for e in exports}
        ) != len(STEPS):
            raise ValueError("missing or duplicate checkpoints")
        mix[letter] = dict(
            steps_with_task=inputs["steps_with_task"],
            coverage=inputs["coverage"],
            modeled_total_usd=report["modeled_total_usd"],
            synthetic_monitor=[e["cpu_replay"] for e in exports],
        )
        for export in exports:
            step = export["end"]
            label = tag(condition, step)
            rows, identity = matched(root, label, reference, raw)
            meta = read(root / f"{label}-dev.json")
            if (
                identity["weights"] != export["fingerprint"]
                or identity["schedule"] != report["schedule_sha256"]
                or meta["spec"] != spec
                or meta.get("step", spec["steps"]) != step
            ):
                raise ValueError("unmatched checkpoint for development comparison")
            files[label] = identity["report_sha256"]
            scores[step].append(skill(rows, "dev", reference["rows"]))
    return {k: np.stack(v) for k, v in scores.items()}, mix


def contrast(rows, differences, final):
    if differences.shape != (2, 48):
        raise ValueError("both seeds and all 48 development datasets required")
    result = estimate(rows, differences, by_task=True, comparisons=2 if final else 1)
    if final:
        result["positive_both_and_adjusted"] = bool(
            min(result["per_seed"]) > 0 and result["bonferroni"]["interval"][0] > 0
        )
    for key in ("categorical", "numeric"):
        keep = [i for i, c in enumerate(rows) if SLICES[key](c)]
        if not keep:
            raise ValueError("empty diagnostic slice")
        result[key] = dict(datasets=len(keep), per_seed=differences[:, keep].mean(1).tolist())
    return result


def compare(root, reference):
    readiness = evaluate(root, reference, STEPS[-1])
    if not readiness["ready_for_pilot_screen"]:
        raise ValueError("learner has not passed the development checks")
    _, raw, meta = official(root / "official" / "single", reference)
    files = {"released": meta["sha256"]}
    mixes = {}
    starts = {}
    base, mixes["10000"] = values(root, "10000", reference, raw, files, starts)
    results = {}
    for key in ("native45", "history-nine"):
        candidate, mixes[key] = values(root, key, reference, raw, files, starts)
        results[key] = {
            str(step): contrast(reference["rows"], candidate[step] - base[step], step == STEPS[-1])
            for step in STEPS
        }
    return dict(
        split="development",
        diagnostic_only=True,
        frozen_primary=None,
        control="10000",
        seeds=list(SEEDS.values()),
        panel_sha256=reference["panel_sha256"],
        reports=files,
        readiness=readiness["positive"],
        training=mixes,
        effects=results,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    save(args.out, compare(args.root, read(args.reference)))
