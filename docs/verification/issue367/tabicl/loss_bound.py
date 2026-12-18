"""Bound what changing the mean and common scale of each table's predictions could explain."""

import argparse
import math
from pathlib import Path
from statistics import fmean

import numpy as np
import paper_errors
from compare_reference import digest, estimate
from context_study import SEEDS, TASKS, read
from encoding_study import save


def decompose(record, *, regression):
    """Use only the squared-error identity, without estimating or applying any correction."""
    mse = record["normalized_mse"]
    bias = record["normalized_bias2"]
    spread = record["prediction_spread"]
    alignment = record["centered_alignment"]
    skill = record["skill"]
    if (
        not all(map(math.isfinite, (mse, bias, spread, alignment, skill)))
        or min(mse, bias, spread) < 0
        or abs(alignment) > 1 + 1e-8
        or not -1 < skill <= 1
        or (spread == 0 and alignment != 0)
    ):
        raise ValueError("invalid loss identity inputs")
    residual = max(0.0, 1 - alignment**2)
    scale_error = (spread - alignment) ** 2
    if not math.isclose(residual + scale_error + bias, mse, rel_tol=1e-8, abs_tol=1e-8):
        raise ValueError("squared-error identity does not hold")
    # Eliminate the unknown context baseline using the saved skill. For regression,
    # skill measures RMSE, so the loss ratio is the square root of the MSE ratio.
    ratio = (1 - skill) / (1 + skill)
    fraction = min(residual / mse, 1.0) if mse else 0.0
    best = ratio * (math.sqrt(fraction) if regression else fraction)
    ceiling = (1 - best) / (1 + best)
    return dict(
        skill=skill,
        residual=residual,
        mean_error=bias,
        spread_error=scale_error,
        upper_skill=ceiling,
    )


def compare(root, reference, tables, mix):
    path = root / f"paper-v2-{mix}-real-10000.json"
    study = read(path)
    if (
        reference["frozen_primary"] is not None
        or not study["diagnostic_only"]
        or study["steps"] != 10000
        or study["seeds"] != list(SEEDS.values())
        or study["panel_sha256"] != reference["panel_sha256"]
        or study["controls_sha256"] != digest(root / "paper-controls.json")
    ):
        raise ValueError("expected matched development endpoints")
    names = [f"paper-v2-{mix}-{letter}" for letter in SEEDS]
    pins = {k: study["reports"][k] for k in ("released", *names)}
    rows = reference["rows"]
    evidence, masks = paper_errors.measurements(root, reference, tables, dict(study, reports=pins))
    for mask, row in zip(masks, rows, strict=True):
        mask.append("categorical" if row["categorical"] else "numeric")

    def summarize(items, tag):
        group = [r for mask, r in zip(masks, items, strict=True) if tag in mask]
        if not group:
            raise ValueError("missing development slice")
        return {"datasets": len(group), **{k: fmean(r[k] for r in group) for k in group[0]}}

    tags = (*TASKS, "binary_minority_below_20pct", "binary_other", "categorical", "numeric")
    summary = {}
    observed = {}
    upper = {}
    for key, measurements in evidence.items():
        decomposed = [
            decompose(r, regression=row["task"] == "regression")
            for r, row in zip(measurements, rows, strict=True)
        ]
        groups = {tag: summarize(decomposed, tag) for tag in tags}
        for t in TASKS:
            if not math.isclose(groups[t]["skill"], study["scores"][key]["task"][t], abs_tol=1e-8):
                raise ValueError("development task score mismatch")
        summary[key] = dict(
            macro=fmean(groups[t]["skill"] for t in TASKS),
            macro_upper=fmean(groups[t]["upper_skill"] for t in TASKS),
            groups=groups,
        )
        observed[key] = np.array([r["skill"] for r in decomposed])
        upper[key] = np.array([r["upper_skill"] for r in decomposed])
    actual = np.stack([observed[k] for k in names])
    bound = np.stack([upper[k] for k in names])
    return dict(
        split="development",
        diagnostic_only=True,
        study_sha256=digest(path),
        panel_sha256=study["panel_sha256"],
        summary=summary,
        observed_minus_released=estimate(rows, actual - observed["released"], by_task=True),
        upper_minus_observed=estimate(rows, bound - actual, by_task=True),
        upper_minus_released=estimate(rows, bound - observed["released"], by_task=True),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--tables", type=Path, required=True)
    parser.add_argument("--mix", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    save(args.out, compare(args.root, read(args.reference), args.tables, args.mix))
