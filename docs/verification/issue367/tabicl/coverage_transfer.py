"""Locate transfer differences on inputs with missing cells or widths beyond the fresh draw."""

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from compare_reference import estimate, matched, official
from context_study import SEEDS, TASKS, read
from encoding_study import save, skill
from official_reference import no_network
from source_effect import record

GROUPS = ("complete", "wide", "missing", "missing_wide")


def group(row):
    n = row["predictors"]
    missing = row["missing"]
    if type(n) is not int or n < 1 or type(missing) is not bool or row["task"] not in TASKS:
        raise ValueError("unexpected input descriptor")
    return GROUPS[int(n > 64) + 2 * int(missing)]


def compact(rows, differences):
    data = estimate(rows, differences)
    return {k: data[k] for k in ("gain", "per_seed", "interval")}


def partition(rows, differences):
    """Retain the original weight of every dataset, including when a group lacks a task."""
    if differences.shape != (2, len(rows)) or not np.isfinite(differences).all():
        raise ValueError("expected paired development differences for two seeds")
    groups = np.array([group(r) for r in rows])
    complete = groups == "complete"
    keep = [r for r, k in zip(rows, complete, strict=True) if k]
    if set(r["task"] for r in keep) != set(TASKS):
        raise ValueError("missing task among complete inputs")
    all_scores = compact(rows, differences)
    parts = {k: compact(rows, differences * (groups == k)) for k in GROUPS}
    recomputed = np.sum([p["per_seed"] for p in parts.values()], axis=0)
    if not np.allclose(recomputed, all_scores["per_seed"], atol=1e-12, rtol=0):
        raise ValueError("unaccounted task contribution")
    return dict(
        all=all_scores,
        contributions=parts,
        complete_only=estimate(keep, differences[:, complete], by_task=True),
    )


def study(root, reference, scale, mixes):
    if (
        reference["frozen_primary"] is not None
        or len(mixes) != len(set(mixes))
        or "10000" not in mixes
    ):
        raise ValueError("expected a development comparison with the control")
    rows = reference["rows"]
    ref, raw, meta = official(root / "official" / "single", reference)
    pins = {"released": meta["sha256"]}
    masks = np.array([group(r) for r in rows])
    if Counter(masks) != dict(complete=33, wide=4, missing=8, missing_wide=3):
        raise ValueError("different development inputs")
    groups = {k: Counter(r["task"] for r in rows if group(r) == k) for k in GROUPS}
    scores = {"released": skill(ref, "dev", rows)}
    for mix in mixes:
        values = []
        for letter in SEEDS:
            label, run = record(root, scale, mix, letter)
            prediction, report = matched(root, label, reference, raw)
            if report["weights"] != run["exports"][10000] or report["schedule"] != run["schedule"]:
                raise ValueError("different trained predictor")
            pins[label] = report["report_sha256"]
            values.append(skill(prediction, "dev", rows))
        scores[mix] = np.stack(values)
    contrasts = {
        f"{k}_minus_{b}": partition(rows, scores[k] - scores[b])
        for k in mixes
        for b in ("released", "10000")
        if k != b
    }
    complete = {}
    for name, value in scores.items():
        by_task = {
            t: np.atleast_2d(value)[
                :, [i for i, r in enumerate(rows) if r["task"] == t and masks[i] == "complete"]
            ]
            .mean(1)
            .tolist()
            for t in TASKS
        }
        complete[name] = dict(macro=np.mean(list(by_task.values()), axis=0).tolist(), task=by_task)
    return dict(
        diagnostic_only=True,
        split="development",
        scale=scale,
        panel_sha256=reference["panel_sha256"],
        reports=pins,
        groups=groups,
        complete_only=complete,
        contrasts=contrasts,
    )


if __name__ == "__main__":
    sys.addaudithook(no_network)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--scale", choices=("paper", "cpu"), required=True)
    parser.add_argument(
        "--mixes",
        nargs="+",
        choices=("10000", "typed", "native45", "history-nine", "codes"),
        required=True,
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    save(args.out, study(args.root, read(args.reference), args.scale, args.mixes))
