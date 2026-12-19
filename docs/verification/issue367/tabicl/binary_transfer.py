"""Audit binary development transfer where minority classes and categories coincide."""

import argparse
import math
import sys
from pathlib import Path

import numpy as np
from compare_reference import IDENTITY
from context_study import read
from encoding_study import save
from mixture367.evaluate_arena import PANEL
from mixture367.tabicl_panel import relative_skill
from novel_queries import MIXES, predictors
from official_reference import no_network
from paper_errors import auc

from r0.modules import comparison

METRICS = ("skill", "auc", "ap")


def measure(classes, context, truth, prediction):
    """Choose the minority in the context. Give all tied scores one precision threshold."""
    if len(classes) != 2 or set(context) != set(classes) or set(truth) != set(classes):
        raise ValueError("need both classes in support and queries")
    count = [context.count(t) for t in classes]
    j = int(count[1] < count[0])
    positive = np.array([y == classes[j] for y in truth])
    p = np.asarray(prediction, dtype=np.float64)
    if (
        p.shape != (len(truth), 2)
        or not ((p >= 0) & (p <= 1)).all()
        or not np.allclose(p.sum(1), 1.0, atol=1e-5, rtol=0)
    ):
        raise ValueError("invalid binary probabilities")
    target = np.eye(2)[[classes.index(y) for y in truth]]
    prior = np.array(count) / len(context)
    constant = float(np.square(prior - target).sum(1).mean())
    errors = np.square(p - target).sum(1)
    scores = p[:, j]
    order = np.argsort(-scores)
    end = np.flatnonzero(np.r_[np.diff(scores[order]) != 0, True])
    true_positives = np.cumsum(positive[order])[end]
    precision = true_positives / (end + 1)
    ap = precision @ np.diff(true_positives, prepend=0) / positive.sum()
    return dict(
        minority_index=j,
        below_20=5 * count[j] < len(context),
        query_rate=float(positive.mean()),
        constant=constant,
        brier=float(errors.mean()),
        minority_brier=float(errors[positive].sum() / len(errors)),
        other_brier=float(errors[~positive].sum() / len(errors)),
        skill=relative_skill(float(errors.mean()), constant),
        auc=auc(positive, scores),
        ap=float(ap),
    )


def values(rows, key):
    return np.array([[x[key] for x in seed] for seed in rows])


def contrast(left, right):
    """Partition an exact change in Brier skill by class before averaging over datasets."""
    n = len(left[0])
    if (
        len(left) != 2
        or len(right) not in (1, 2)
        or not n
        or any(len(s) != n for s in left + right)
    ):
        raise ValueError("expected two matched seeds and one or two controls")
    c = values(left, "constant")
    if not (c == c[0]).all() or not (c == values(right, "constant")).all() or not (c > 0).all():
        raise ValueError("unmatched constant")
    delta = {key: values(left, key) - values(right, key) for key in METRICS}
    factor = 2 * c / ((c + values(left, "brier")) * (c + values(right, "brier")))
    for name in ("minority", "other"):
        key = name + "_brier"
        delta[name] = factor * (values(right, key) - values(left, key))
    if not np.allclose(delta["skill"], delta["minority"] + delta["other"], atol=1e-12, rtol=0):
        raise ValueError("unaccounted binary errors")
    draws = np.random.default_rng(36779).integers(n, size=(10000, n))
    return {
        key: dict(
            gain=float(d.mean()),
            seeds=d.mean(1).tolist(),
            interval=np.quantile(d.mean(0)[draws].mean(1), [0.025, 0.975]).tolist(),
        )
        for key, d in delta.items()
    }


def measured(cases, reference, tables):
    rows = {name: [] for name in cases}
    masks = []
    panel = comparison.arena_panel(PANEL)
    if len(panel) != 48 or any(len(v) != 48 or len(d) != 48 for v, d in cases.values()):
        raise ValueError("incomplete panel")
    for i, (spec, control) in enumerate(zip(panel, reference["rows"], strict=True)):
        if control["task"] != "binary":
            continue
        episode = comparison.arena_table(tables, spec).episode
        view = episode.predictor_view()
        expected = dict(
            did=spec.did,
            task=view.task_type,
            source_sha256=episode.source_task_id,
            split_sha256=episode.episode_id,
            classes=list(view.classes),
            query_ids=list(view.query_ids),
        )
        cat = any(f.kind == "categorical" for f in view.features)
        if any(control[k] != expected[k] for k in IDENTITY[:4]) or cat != bool(
            control["categorical"]
        ):
            raise ValueError("changed binary development table or features")
        for name, (reported, details) in cases.items():
            raw = details[i]
            if any(raw[k] != expected[k] for k in IDENTITY) or reported[i]["did"] != spec.did:
                raise ValueError("unmatched labels, classes or query sequence")
            entry = measure(
                view.classes, view.context_targets, episode.query_targets, raw["values"]
            )
            if not math.isclose(
                entry["constant"], control["simple"], rel_tol=1e-10
            ) or not math.isclose(entry["brier"], reported[i]["error"], rel_tol=1e-10):
                raise ValueError("saved binary loss did not replay")
            rows[name].append(entry)
        rare = rows["released"][-1]["below_20"]
        masks.append(dict(all=True, below_20=rare, categorical=cat, both=cat and rare))
    return rows, masks


def study(root, reference, tables, scale, mixes, *, seal=None):
    cases, pins, families = predictors(root, reference, scale, mixes, seal=seal)
    scores, masks = measured(cases, reference, tables)
    groups = {}
    for key, count in (("all", 29), ("below_20", 16), ("categorical", 20), ("both", 11)):
        data = {
            label: [[r for r, m in zip(scores[k], masks, strict=True) if m[key]] for k in names]
            for label, names in families.items()
        }
        if any(len(s) != count for model in data.values() for s in model):
            raise ValueError("binary development group changed")
        absolute = {
            name: {k: values(d, k).mean(1).tolist() for k in METRICS} for name, d in data.items()
        }
        effects = {}
        if key in ("all", "both"):
            for name in mixes:
                other = "released" if name == "10000" else "10000"
                effects[f"{name}_minus_{other}"] = contrast(data[name], data[other])
            if "codes" in mixes and "typed" in mixes:
                effects["typed_minus_codes"] = contrast(data["typed"], data["codes"])
        groups[key] = dict(
            datasets=count,
            mean_prevalence=float(values(data["released"], "query_rate").mean()),
            scores=absolute,
            effects=effects,
        )
    return dict(
        diagnostic_only=True,
        split="development",
        scale=scale,
        panel_sha256=reference["panel_sha256"],
        groups=groups,
        reports=pins,
        **({"seal": seal} if seal else {}),
    )


if __name__ == "__main__":
    sys.addaudithook(no_network)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--tables", type=Path, required=True)
    parser.add_argument("--scale", choices=["cpu", "paper"], required=True)
    parser.add_argument("--mixes", choices=MIXES, nargs="+", required=True)
    parser.add_argument("--seal", help="SHA-256 of the fixed matched study")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = study(
        args.root, read(args.reference), args.tables, args.scale, args.mixes, seal=args.seal
    )
    save(args.out, result)
