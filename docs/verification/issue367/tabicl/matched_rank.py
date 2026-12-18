"""Development ranking of fixed mixtures with paired dataset uncertainty."""

from collections import Counter
from itertools import combinations
from math import comb

import numpy as np
from compare_reference import estimate
from context_study import TASKS
from encoding_study import SLICES

CONTROL = "10000"
NAMES = (CONTROL, "typed", "blend", "more", "pair", "search")
PANELS = dict(binary=29, multiclass=7, regression=12)


def check_panel(rows):
    if (
        len({r["did"] for r in rows}) != 48
        or Counter(r["task"] for r in rows) != PANELS
        or sum(r["imbalanced"] for r in rows) != 16
        or any(r["imbalanced"] and r["task"] != "binary" for r in rows)
    ):
        raise ValueError("unexpected development datasets or imbalance definition")


def slice_effects(rows, values, control):
    masks = {k: SLICES[k] for k in ("categorical", "numeric", "wide", "missing")}
    masks["imbalanced"] = lambda row: row["imbalanced"]
    masks["other_binary"] = lambda row: row["task"] == "binary" and not row["imbalanced"]
    result = {}
    for key, keep in masks.items():
        ids = [i for i, row in enumerate(rows) if keep(row)]
        if not ids:
            raise ValueError(f"empty slice {key}")
        delta = values[:, ids] - control[:, ids]
        result[key] = dict(
            datasets=len(ids),
            mean=float(values[:, ids].mean()),
            gain=float(delta.mean()),
            per_seed=delta.mean(1).tolist(),
        )
    return result


def summarize(rows, values, control):
    score = estimate(rows, values, by_task=True)
    by_task = {task: float(np.mean(score["task"][task])) for task in TASKS}
    delta = estimate(rows, values - control, by_task=True)
    below = [task for task in TASKS if float(np.mean(delta["task"][task])) < -0.02 - 1e-14]
    return dict(
        macro=score["gain"],
        per_seed=score["per_seed"],
        interval=score["interval"],
        task=by_task,
        task_per_seed=score["task"],
        task_intervals=score["task_intervals"],
        vs_control=delta,
        below_guard=below,
        slices=slice_effects(rows, values, control),
    )


def recount(trials, names):
    """Apply the same two-stage decision to repeated, paired samples of datasets."""
    per_seed = trials.mean(axis=3)
    scores = per_seed.mean(axis=2)
    weaker = per_seed.min(axis=2)
    valid = ((trials - trials[:, :1]).mean(axis=2) >= -0.02 - 1e-14).all(axis=2)
    # names follow NAMES with the original control first. Lexsort preserves a full tie.
    order = np.lexsort((-weaker, -scores), axis=1)
    eligible = np.take_along_axis(valid, order, axis=1)
    chosen = order[np.arange(len(order)), eligible.argmax(axis=1)]
    return dict(
        empirical=dict(Counter(names[j] for j in order[:, 0])),
        carry_forward=dict(Counter(names[j] for j in chosen)),
    )


def sensitivity(rows, values):
    """Quantify dependence on the development sample without altering the primary result."""
    names = list(values)
    all_scores = np.stack(list(values.values()))
    rng = np.random.default_rng(36709)
    omit = []
    draws = []
    for task in TASKS:
        indices = np.array([i for i, row in enumerate(rows) if row["task"] == task])
        omit.append(
            np.stack(
                [all_scores[:, :, indices[indices != j]].mean(axis=2) for j in range(len(rows))]
            )
        )
        sample = rng.integers(len(indices), size=(10000, len(indices)))
        values_by_dataset = all_scores[:, :, indices].transpose(2, 0, 1)
        draws.append(values_by_dataset[sample].mean(axis=1))
    return dict(
        omit_one=recount(np.stack(omit, axis=3), names),
        resample=recount(np.stack(draws, axis=3), names),
        each_dataset={k: float(v.mean()) for k, v in values.items()},
    )


def rank(rows, raw):
    check_panel(rows)
    if CONTROL not in raw or set(raw).difference(NAMES):
        raise ValueError("missing control or unknown recipe")
    values = {k: np.asarray(raw[k], dtype=float) for k in NAMES if k in raw}
    for v in values.values():
        if v.shape != (2, 48) or not np.isfinite(v).all() or (np.abs(v) > 1).any():
            raise ValueError("two complete sets of per-dataset skills are required")
    scores = {k: summarize(rows, v, values[CONTROL]) for k, v in values.items()}

    def order(name):
        s = scores[name]
        return -s["macro"], -min(s["per_seed"]), name != CONTROL

    ranking = sorted(values, key=order)
    pick = next(k for k in ranking if not scores[k]["below_guard"])
    missing = [k for k in NAMES if k not in values]
    comparisons = comb(len(NAMES), 2)
    contrasts = []
    for higher, lower in combinations(ranking, 2):
        change = estimate(
            rows, values[higher] - values[lower], by_task=True, comparisons=comparisons
        )
        positive = min(change["per_seed"]) > 0 and change["bonferroni"]["interval"][0] > 0
        contrasts.append(dict(higher=higher, lower=lower, positive=positive, **change))
    clear = (
        not missing
        and pick == ranking[0]
        and all(c["positive"] for c in contrasts if c["higher"] == pick)
    )
    return dict(
        empirical=ranking[0],
        carry_forward=pick,
        clear=clear,
        ranking=ranking,
        missing=missing,
        scores=scores,
        contrasts=contrasts,
        sensitivity=sensitivity(rows, values),
    )
