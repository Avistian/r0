"""Readable scores and ranking by dataset for a matched development comparison."""

import argparse
from pathlib import Path
from statistics import fmean, median

import numpy as np
from compare_reference import digest, matched, official
from context_study import TASKS, read
from encoding_study import SLICES, save, skill
from paper_learning import SEEDS
from paper_transfer import simple_models
from plan_mixtures import DRAWS


def ranks(losses):
    """Rank methods within a dataset and seed, giving exact ties their average rank."""
    if losses.ndim != 3 or not np.isfinite(losses).all() or (losses < 0).any():
        raise ValueError("need finite nonnegative losses for every method")
    own = losses[..., None]
    others = losses[..., None, :]
    return 0.5 + (others < own).sum(-1) + 0.5 * (others == own).sum(-1)


def metrics(rows):
    by_task = {}
    for task in TASKS:
        group = [r for r in rows if r["task"] == task]
        if task == "regression":
            errors = [r["rmse"] for r in group]
            values = dict(
                mean_rmse=fmean(errors),
                median_rmse=median(errors),
                coverage90=fmean(r["coverage90"] for r in group),
            )
        else:
            values = {
                k: fmean(r[k] for r in group) for k in ("brier", "accuracy", "log_loss", "ece")
            }
        by_task[task] = dict(tables=len(group), **values)
    return by_task


def summarize(root, reference, mixes):
    if reference["frozen_primary"] is not None or len(mixes) != len(set(mixes)):
        raise ValueError("expected separate conditions on the development panel")
    released, raw, meta = official(root / "official" / "single", reference)
    checks = root / "paper-controls.json"
    controls = reference["rows"]
    panel = reference["panel_sha256"]
    if len(controls) != 48 or sum(r["queries"] for r in released) != 40837:
        raise ValueError("incomplete development inputs")
    fixed = {
        "constant": [dict(c, error=c["simple"]) for c in controls],
        **simple_models(checks, panel, released),
        "tree": [dict(c, error=c["boosted_tree"]) for c in controls],
        "released": released,
    }
    methods = [*fixed, *mixes]
    details = {"released": metrics(released)}
    files = {"controls": digest(checks), "released": meta["sha256"]}
    results = {}
    for mix in mixes:
        path = root / f"paper-v2-{mix}-real-10000.json"
        study = read(path)
        if (
            study["split"] != "development"
            or study["steps"] != 10000
            or study["seeds"] != list(SEEDS.values())
            or study["controls_sha256"] != files["controls"]
            or study["reports"]["released"] != files["released"]
            or study["panel_sha256"] != panel
        ):
            raise ValueError("different full-length study")
        files[mix] = digest(path)
        for letter in SEEDS:
            label = f"paper-v2-{mix}-{letter}"
            rows, identity = matched(root, label, reference, raw)
            if identity["report_sha256"] != study["reports"][label]:
                raise ValueError("different development predictions")
            details[label] = metrics(rows)
            results[mix, letter] = rows
    losses = []
    skills = []
    for letter in SEEDS:
        cases = [*fixed.values(), *(results[mix, letter] for mix in mixes)]
        losses.append([[r["error"] for r in rows] for rows in cases])
        skills.append([skill(rows, "dev", controls) for rows in cases])
    loss = np.transpose(np.asarray(losses), (0, 2, 1))
    score = np.transpose(np.asarray(skills), (0, 2, 1))
    order = ranks(loss)
    groups = {"all": lambda c: True, **SLICES}
    groups.update(narrow=lambda c: not SLICES["wide"](c), complete=lambda c: not c["missing"])
    for name in TASKS:
        groups[name] = lambda c, task=name: c["task"] == task
    report = {}
    for name, mask in groups.items():
        keep = [i for i, row in enumerate(controls) if mask(row)]
        if not keep:
            raise ValueError("empty diagnostic slice")
        report[name] = dict(
            datasets=len(keep),
            mean_rank=dict(zip(methods, order[:, keep].mean((0, 1)).tolist(), strict=True)),
            mean_skill=dict(zip(methods, score[:, keep].mean((0, 1)).tolist(), strict=True)),
        )
    return dict(
        split="development",
        diagnostic_only=True,
        frozen_primary=None,
        panel_sha256=panel,
        sources=files,
        raw=details,
        slices=report,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--mixes", choices=DRAWS, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    save(args.out, summarize(args.root, read(args.reference), args.mixes))
