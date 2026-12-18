"""Does permuting a group of synthetic features change held-out context predictions?"""

import argparse
import sys
from pathlib import Path
from statistics import fmean

import numpy as np
from audit_typed_graph import stream
from context_study import read
from encoding_study import save
from graph_pool import published
from mixture367 import nominal, tabicl_train, training_windows
from mixture367.mixture_validation import relative_skill
from official_reference import no_network
from replay_origins import sha
from sklearn.tree import DecisionTreeRegressor


def shuffle(x, mask, rng):
    """Preserve joint values within a feature group, breaking its link to the other columns."""
    changed = x.copy()
    changed[:, mask] = x[rng.permutation(len(x))][:, mask]
    return changed


def measure(x, labels, classes, categorical, seed):
    if (
        x.ndim != 2
        or x.shape[0] != 3072
        or labels.shape != (3072,)
        or categorical.shape != (x.shape[1],)
        or categorical.dtype != bool
        or not np.isfinite(x).all()
        or not np.isfinite(labels).all()
    ):
        raise ValueError("use only the 3072 context rows and their feature types")
    groups = training_windows.partition(labels, classes)
    fit, test = groups[:3].ravel(), groups[3]
    if classes:
        y = np.eye(classes)[labels]
    else:
        y = labels.astype(np.float64)[:, None]
        y /= np.max(np.abs(y[fit])) or 1
    x = x.astype(np.float64)
    x /= np.maximum(np.max(np.abs(x[fit]), axis=0), np.finfo(np.float32).tiny)
    x = x.clip(-1e8, 1e8)
    above = np.array(
        [flag and np.unique(x[fit, j]).size > 32 for j, flag in enumerate(categorical)]
    )
    learner = DecisionTreeRegressor(max_depth=10, min_samples_leaf=8, random_state=seed)
    learner.fit(x[fit], y[fit])

    def loss(prediction):
        squared = np.square(y[test] - prediction).sum(axis=1).mean()
        return float(squared if classes else np.sqrt(squared))

    constant = loss(y[fit].mean(axis=0))

    def predict(values):
        return relative_skill(loss(learner.predict(values).reshape(len(test), -1)), constant)

    skill = predict(x[test])
    out = dict(score=skill)
    for name, mask in (("categories", categorical), ("numbers", ~categorical), ("above_32", above)):
        out[f"has_{name}"] = bool(mask.any())
        rng = np.random.default_rng([36745, seed])
        out[f"drop_{name}"] = (
            skill - fmean(predict(shuffle(x[test], mask, rng)) for _ in range(8))
            if mask.any()
            else 0.0
        )
    return out


def describe(rows):
    results = dict(tables=len(rows), skill=fmean(r["score"] for r in rows))
    for group in ("categories", "numbers", "above_32"):
        exposed = [r for r in rows if r[f"has_{group}"]]
        values = np.asarray([r[f"drop_{group}"] for r in exposed])
        if len(values):
            results[group] = dict(
                tables=len(exposed),
                skill=fmean(r["score"] for r in exposed),
                mean_drop=float(values.mean()),
                median_drop=float(np.median(values)),
                above_0_01=int((values > 0.01).sum()),
                below_minus_0_01=int((values < -0.01).sum()),
            )
    return results


def rare_windows(labels):
    """Count actual supports whose minority share is strictly below one fifth."""
    if labels.shape != (3072,) or not np.array_equal(np.unique(labels), [0, 1]):
        raise ValueError("need a complete binary support")
    groups = training_windows.partition(labels, 2)
    ones = np.count_nonzero(labels[groups], axis=1)
    return int(np.count_nonzero(5 * np.minimum(ones, groups.shape[1] - ones) < groups.shape[1]))


def binary_groups(rows):
    binary = [r for r in rows if r["task"] == "binary"]
    result = dict(
        below_20pct=sum(r["rare"] for r in binary),
        categorical_below_20pct=sum(r["rare"] for r in binary if r["has_categories"]),
    )
    for name, sizes in (("none", (0,)), ("some", (1, 2, 3)), ("all_four", (4,))):
        chosen = [r for r in binary if r["rare"] in sizes]
        result[name] = describe(chosen) if chosen else dict(tables=0)
    return result


def sources(root, audit):
    if audit is None:
        receipt, rows = published(root)
        return [(r, r["task_type"], r["classes"], r["seed"]) for r in rows], dict(
            index_sha256=receipt["index_sha256"]
        )
    _, outcomes, accepted = stream(root)
    if outcomes != audit["outcomes"] or audit["selection_sha256"] != sha(
        (root / "selection.jsonl").read_bytes()
    ):
        raise ValueError("different accepted inputs")
    return [(r, req.task, req.classes, req.seed) for r, req in accepted], dict(
        selection_sha256=audit["selection_sha256"]
    )


def check(root, audit, *, binary=False):
    accepted, provenance = sources(root, audit)
    rows = []
    for i, (row, task, classes, seed) in enumerate(accepted, 1):
        if row["vocabulary"] != "declared":
            raise ValueError("use the original declared graph vocabulary")
        view, _ = tabicl_train.sample(root, row, 3072, 1024)
        if view.task_type != task or len(view.classes) != classes:
            raise ValueError("unexpected graph task or vocabulary")
        x = nominal.graph_codes(view).values[:3072]
        categorical = np.asarray([f.kind == "categorical" for f in view.features])
        y = np.asarray(view.context_targets, dtype=int if classes else float)
        result = measure(x, y, classes, categorical, seed)
        if task == "binary" and binary:
            result["rare"] = rare_windows(y)
        rows.append(dict(task=task, **result))
        if i % 48 == 0 or i == len(accepted):
            print(f"scored={i}/{len(accepted)}", flush=True)
    by_task = {
        task: describe([r for r in rows if r["task"] == task])
        for task in ("binary", "multiclass", "regression")
    }
    return dict(
        diagnostic_only=True,
        split="within synthetic context",
        **provenance,
        fitting_rows=2304,
        scoring_rows=768,
        permutations=8,
        all=describe(rows),
        by_task=by_task,
        **({"binary_supports": binary_groups(rows)} if binary else {}),
    )


if __name__ == "__main__":
    sys.addaudithook(no_network)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--audit", type=Path)
    source.add_argument("--published", action="store_true")
    parser.add_argument("--binary-supports", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    audit = None if args.published else read(args.audit)
    save(args.out, check(args.root, audit, binary=args.binary_supports or args.published))
