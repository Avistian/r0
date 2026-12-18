"""Is this fixed learner informative enough to screen training mixtures on development data?"""

import argparse
from pathlib import Path

import numpy as np
from compare_reference import digest, estimate, matched, official
from context_study import read
from encoding_study import bootstrap, save, skill
from paper_learning import SEEDS, name
from paper_panels import linked, measure, summary
from paper_transfer import simple_models


def positive(contrast):
    values = np.asarray(contrast["per_seed"], dtype=float)
    limits = np.asarray(contrast["interval"], dtype=float)
    if (
        values.shape != (2,)
        or limits.shape != (2,)
        or not np.isfinite((values, limits)).all()
        or limits[0] > limits[1]
    ):
        raise ValueError("expected two seeds and an ordered paired interval")
    return bool(values.min() > 0 and limits[0] > 0)


def weights(root, label, step, letter):
    if step == 2500:
        item = read(root / "paper-learning-2500.json")["runs"][label]
        return item["weights"], item["exposure"]["schedule_sha256"]
    report = read(root / f"{label}-learning-{step}.json")
    export = report["reservations"][-1]
    if (
        not report["diagnostic_only"]
        or report["seed"] != SEEDS[letter]
        or label != "paper-" + report["condition"]
        or report["steps"] != report["total_steps"]
        or export["end"] != step
        or not export["planned"]
    ):
        raise ValueError("expected final checkpoint and matched seed")
    return export["fingerprint"], report["schedule_sha256"]


def evaluate(root, reference, step):
    cases = {}
    for letter in SEEDS:
        label = name(step, letter)
        cases[label] = weights(root, label, step, letter)
    return paired_checks(root, reference, step, cases)


def paired_checks(root, reference, step, cases):
    """Keep the original checks identical for the two model sizes."""
    if reference["frozen_primary"] is not None:
        raise ValueError("development comparisons only")
    if len(cases) != len(SEEDS) or len({w for w, _ in cases.values()}) != len(SEEDS):
        raise ValueError("expected different weights for both seeds")
    ref, raw, meta = official(root / "official" / "single", reference)
    controls = reference["rows"]
    linear = root / "paper-controls.json"
    simple = simple_models(linear, reference["panel_sha256"], ref)
    labels = {}
    deltas = []
    real = []
    reports = {"controls": digest(linear), "released": meta["sha256"]}
    anchor = None
    for label, (fingerprint, schedule) in cases.items():
        rows, info = matched(root, label, reference, raw)
        if info["weights"] != fingerprint or info["schedule"] != schedule:
            raise ValueError("evaluation and training checkpoints differ")
        real.append(skill(rows, "dev", controls))
        file = root / f"{label}-panel.json"
        panel = read(file)
        rows = linked(panel, fingerprint, "panel", anchor)
        if anchor is None:
            anchor = panel
        result = summary(panel, rows, "panel")
        shuffled = measure(rows, "shuffled")
        normal = measure(rows, "loss")
        labels[label] = dict(shuffled=float(shuffled.mean()), **result)
        deltas.append(normal - shuffled)
        reports[label] = dict(panel=digest(file), development=info["report_sha256"])
    real = np.stack(real)
    contrasts = {
        key: estimate(ref, real - skill(simple[key], "dev", controls)) for key in ("linear", "knn")
    }
    contrasts["permuted_labels"] = bootstrap(anchor["rows"], np.stack(deltas), "panel")
    checks = {k: positive(v) for k, v in contrasts.items()}
    return dict(
        diagnostic_only=True,
        frozen_primary=None,
        steps=step,
        seeds=list(SEEDS.values()),
        development_sha256=reference["panel_sha256"],
        mechanisms_sha256=anchor["panel_sha256"],
        reports=reports,
        mechanisms=labels,
        contrasts=contrasts,
        positive=checks,
        ready_for_pilot_screen=all(checks.values()),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--step", type=int, choices=(2500, 10000), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    save(args.out, evaluate(args.root, read(args.reference), args.step))
