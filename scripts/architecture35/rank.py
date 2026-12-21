"""Task-balanced paired contrasts with a fixed comparison family and no seed selection."""

from collections import Counter

import numpy as np
from mixture367.mixture_validation import relative_skill

from . import continuation, evaluate, frozen, monitors, stability, train

TASKS = dict(binary=29, multiclass=7, regression=12)
CONTROL = "tabicl"
SLICES = {
    "wide": lambda r: r["features"] > 64,
    "categorical": lambda r: r["categorical"],
    "numeric": lambda r: not r["categorical"],
    "missing": lambda r: r["missing"],
    "imbalanced_binary": lambda r: r.get("imbalanced", False),
    "other_binary": lambda r: r["task"] == "binary" and not r["imbalanced"],
}


def estimate(tasks, values, *, profile="small", extend=False):
    """Resample datasets, always retaining the same seeds and condition pair."""
    if Counter(tasks) != TASKS or values.shape != (2, 48) or not np.isfinite(values).all():
        raise ValueError("expected the paired 48 development datasets and both seeds")
    rng = np.random.default_rng(36709)
    per_task = {}
    per_seed = np.zeros(2)
    draws = np.zeros(10000)
    intervals = {}
    for task, count in TASKS.items():
        subset = values[:, np.array(tasks) == task]
        per_task[task] = float(subset.mean())
        per_seed += subset.mean(axis=1) / 3
        ids = rng.integers(count, size=(len(draws), count))
        sampled = subset.mean(axis=0)[ids].mean(axis=1)
        intervals[task] = np.quantile(sampled, [0.025, 0.975]).tolist()
        draws += sampled / 3
    looks = 2 if extend else 1
    tail = 0.025 / ((len(train.arms(profile)) - 1) * looks)
    return dict(
        overall=float(per_seed.mean()),
        by_task=per_task,
        per_seed=per_seed.tolist(),
        seed_reversal=bool(per_seed[0] * per_seed[1] < 0),
        opposite_datasets=int((values[0] * values[1] < 0).sum()),
        ci95=np.quantile(draws, [0.025, 0.975]).tolist(),
        family_ci=np.quantile(draws, [tail, 1 - tail]).tolist(),
        task_ci95=intervals,
        wins_each_seed=(values > 0).sum(axis=1).tolist(),
        wins_both=int((values.min(axis=0) > 0).sum()),
    )


def admission(effect, peak, *, extend=False):
    checks = dict(
        gain=effect["overall"] >= 0.01,
        task_floor=min(effect["by_task"].values()) >= -0.02,
        memory=peak is not None and 0 < peak <= 64,
    )
    if extend:
        checks.update(
            both_seeds=min(effect["per_seed"]) > 0,
            adjusted_lower=effect["family_ci"][0] > 0,
        )
    return dict(eligible=all(checks.values()), checks=checks)


def ready(checks, method, *, profile="small", steps=train.RETRY_STEPS, extend=False):
    if extend and profile != "medium":
        return False
    if profile == "medium":
        if method != "muon" or steps not in ((continuation.STEPS,) if extend else train.LONG_STEPS):
            return False
    elif profile != "small" or method not in stability.METHODS or steps != train.RETRY_STEPS:
        return False
    expected = {(a, s) for a in train.arms(profile) for s in frozen.SCHEDULES}
    if len(checks) != len(expected):
        return False
    return {(r["arm"], r["seed"]) for r in checks} == expected and all(
        r["method"] == method
        and r["step"] == steps
        and (profile != "medium" or r.get("monitor") == monitors.DATA)
        and r["passed"]
        and stability.passes(r["metrics"], profile=profile)
        for r in checks
    )


def summarize(
    rows, values, peaks, *, checks, method, profile="small", steps=train.RETRY_STEPS, extend=False
):
    if not ready(checks, method, profile=profile, steps=steps, extend=extend):
        raise ValueError("architecture comparison blocked by stability checks")
    tasks = [r["task"] for r in rows]
    arms = train.arms(profile)
    if set(values) != set(arms) or set(peaks) != set(arms):
        raise ValueError("expected all registered architectures")
    cells = {}
    for arm in arms:
        scores = values[arm]
        stats = estimate(tasks, scores, profile=profile, extend=extend)
        changes = scores - values[CONTROL]
        contrast = estimate(tasks, changes, profile=profile, extend=extend)
        slices = {}
        for label, fn in SLICES.items():
            subset = [i for i, r in enumerate(rows) if fn(r)]
            if not subset:
                raise ValueError("missing development slice")
            slices[label] = dict(datasets=len(subset), delta=float(changes[:, subset].mean()))
        cells[arm] = dict(
            skill=stats,
            vs_control=contrast,
            slices=slices,
            decision=admission(contrast, peaks[arm], extend=extend) if arm != CONTROL else None,
        )
    order = sorted(cells, key=lambda k: -cells[k]["skill"]["overall"])
    carry = [
        k
        for k in order
        if cells[order[0]]["skill"]["overall"] - cells[k]["skill"]["overall"] <= 0.01
    ]
    eligible = [k for k in order if k != CONTROL and cells[k]["decision"]["eligible"]]
    return dict(cells=cells, order=order, within_one_point=carry, eligible=eligible)


def check_model(metadata, recipe, step, fingerprint):
    if metadata != dict(recipe=recipe.record(), step=step, fingerprint=fingerprint):
        raise ValueError("unpaired checkpoint, seed or recipe")


def matched(reports, qualification, runs, *, step):
    horizon = qualification["steps"]
    if step not in (0, horizon // 2, horizon):
        raise ValueError("unknown checkpoint")
    arms = train.arms(qualification["profile"])
    expected = {(a, s) for a in arms for s in frozen.SCHEDULES}
    if set(reports) != expected:
        raise ValueError("unpaired cells")
    fields = (
        *evaluate.KEYS,
        "context",
        "queries",
        "simple",
        "features",
        "categorical",
        "missing",
        "imbalanced",
    )
    reference = reports[CONTROL, min(frozen.SCHEDULES)]["rows"]
    values = {}
    for arm in arms:
        data = []
        for seed in frozen.SCHEDULES:
            recipe = train.Recipe.qualified(arm, seed, qualification)
            check_model(
                reports[arm, seed]["model"], recipe, step, runs[arm, seed]["fingerprints"][step]
            )
            rows = reports[arm, seed]["rows"]
            evaluate.check_panel(rows)
            scores = []
            for row, control in zip(rows, reference, strict=True):
                if any(row.get(k) != control.get(k) for k in fields):
                    raise ValueError("unmatched episode or baseline")
                score = relative_skill(row["error"], row["simple"])
                if score != row["skill"]:
                    raise ValueError("inconsistent Skill")
                scores.append(score)
            data.append(scores)
        values[arm] = np.asarray(data)
    return reference, values
