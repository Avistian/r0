"""What can switching among these exact runs explain on the development panel?"""

import argparse
import hashlib
import json
from pathlib import Path

import course_replay as replay
import numpy as np

REFERENCES = ("tree", "released")


def summarize(tasks, score, refs):
    task = {k: float(score[tasks == k].mean()) for k in replay.TASKS}
    macro = sum(task.values()) / len(task)
    below, delta = {}, {}
    for j, name in enumerate(REFERENCES):
        change = score - refs[:, j]
        below[name] = int((change < 0).sum())
        delta[name] = float(np.mean([change[tasks == k].mean() for k in replay.TASKS]))
    return dict(macro=macro, task=task, below=below, delta=delta)


def contrast(tasks, paired, samples, tail):
    # The reference makes one prediction per example, shared by both seed comparisons.
    per_task = {k: paired[tasks == k].mean(axis=0) for k in replay.TASKS}
    seeds = np.mean(list(per_task.values()), axis=0)
    bounds = np.quantile(samples, [0.025, 0.975, tail, 1 - tail])
    return dict(
        mean=float(seeds.mean()),
        seeds=seeds.tolist(),
        task={k: float(v.mean()) for k, v in per_task.items()},
        wins_both=int((paired > 0).all(axis=1).sum()),
        interval=bounds[:2].tolist(),
        simultaneous=bounds[2:].tolist(),
    )


def analyze(raw, sha256):
    if hashlib.sha256(raw).hexdigest() != sha256:
        raise ValueError("the error matrix does not match its saved digest")
    names, tasks, refs, values = replay.errors(raw)
    if tuple(names) != replay.NAMES:
        raise ValueError("need all six recipes and both training seeds")
    groups = [tasks == k for k in replay.TASKS]
    original = np.stack([values[mask].mean(axis=0) for mask in groups])
    scores, _ = replay.evaluate(original, names)
    top = next(iter(scores))
    # A hypothetical choice may use a dataset's answers to pick the recipe.
    # Average the two skills first. The last bound even allows picking a seed.
    means = values.mean(axis=2)
    by_task = np.empty(len(tasks))
    task_winners = {}
    for k, mask in zip(replay.TASKS, groups, strict=True):
        best = means[mask].mean(axis=0).argmax()
        task_winners[k] = names[best]
        by_task[mask] = means[mask, best]
    bounds = {
        "task": by_task,
        "dataset": means.max(axis=1),
        "dataset_seed": values.max(axis=(1, 2)),
    }
    hindsight = {k: summarize(tasks, v, refs) for k, v in bounds.items()}
    ladder = [scores[top]["mean"], *(v["macro"] for v in hindsight.values())]
    if min(np.diff(ladder)) < -1e-12:
        raise ValueError("inconsistent scores under a more flexible choice")

    # Resample the same datasets for the six fixed pairs and both references.
    family = len(names) * len(REFERENCES)
    _, bootstrap = replay.replicates(tasks, np.column_stack((means, refs)))
    trials = bootstrap.mean(axis=1)
    comparisons = {}
    for i, recipe in enumerate(names):
        comparisons[recipe] = {}
        for j, ref in enumerate(REFERENCES):
            changes = values[:, i] - refs[:, j, None]
            samples = trials[:, i] - trials[:, len(names) + j]
            comparisons[recipe][ref] = contrast(tasks, changes, samples, 0.025 / family)
    return dict(
        diagnostic_only=True,
        errors_sha256=sha256,
        family_size=family,
        best_fixed=top,
        fixed_score=scores[top]["mean"],
        references={
            k: float(np.mean([refs[mask, j].mean() for mask in groups]))
            for j, k in enumerate(REFERENCES)
        },
        comparisons=comparisons,
        task_winners=task_winners,
        hindsight=hindsight,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("errors", type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.errors.read_bytes(), args.sha256)
    with args.out.open("x") as f:
        json.dump(result, f, sort_keys=True, separators=(",", ":"), allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
