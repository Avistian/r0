"""Paired development curves for one uninterrupted learning-rate schedule across exports."""

import argparse
from pathlib import Path

import numpy as np
from compare_reference import digest, estimate, matched, official
from context_study import read
from encoding_study import save, skill
from mixture367 import modal_reference
from panel_study import development
from paper_learning import SEEDS, name
from paper_transfer import simple_models
from scale_learning import tag


def compare(root, reference, template, stop):
    if reference["frozen_primary"] is not None:
        raise ValueError("use only the development panel")
    ref, raw, meta = official(root / "official" / "single", reference)
    controls = reference["rows"]
    checks = root / "paper-controls.json"
    baseline = read(root / "paper-learning-2500.json")
    reports = {"released": meta["sha256"]}
    cases = {
        "released": ref,
        "tree": [dict(c, error=c["boosted_tree"]) for c in controls],
        "constant": [dict(c, error=c["simple"]) for c in controls],
        **simple_models(checks, reference["panel_sha256"], ref),
    }
    groups = {}
    for letter, seed in SEEDS.items():
        condition = f"{template}-{letter}"
        spec = modal_reference.spec(condition)
        path = root / f"paper-{condition}-learning-{stop}.json"
        data = read(path)
        exports = {item["end"]: item for item in data["reservations"] if item["planned"]}
        if (
            data["steps"] != stop
            or data["total_steps"] != spec["steps"]
            or data["seed"] != seed
            or data["condition"] != condition
            or not data["diagnostic_only"]
            or data["balanced_validation_sha256"] != baseline["balanced_validation_sha256"]
            or sorted(exports)
            != list(range(spec["segment_steps"], stop + 1, spec["segment_steps"]))
            or stop not in exports
        ):
            raise ValueError("expected matched seeds, validation and checkpoint boundaries")
        original = name(2500, letter)
        previous = baseline["runs"][original]
        expected = [
            ("earlier", original, previous["weights"], previous["exposure"]["schedule_sha256"])
        ]
        for step, export in exports.items():
            expected.append(
                (step, tag(condition, step), export["fingerprint"], data["schedule_sha256"])
            )
        if previous["initial"] != data["initial"]:
            raise ValueError("different initial weights")
        for stage, label, fingerprint, schedule in expected:
            rows, identity = matched(root, label, reference, raw)
            if identity["weights"] != fingerprint or identity["schedule"] != schedule:
                raise ValueError("scores and retained exports differ")
            if stage != "earlier":
                report = read(root / f"{label}-dev.json")
                index = report.get("step", spec["steps"])
                if report["spec"] != spec or index != stage:
                    raise ValueError("wrong checkpoint or training settings")
            reports[label] = identity["report_sha256"]
            cases[label] = rows
            groups.setdefault(stage, []).append(label)
    summary = {k: development(rows, controls) for k, rows in cases.items()}
    values = {k: skill(rows, "dev", controls) for k, rows in cases.items()}
    for stage, names in groups.items():
        if len(names) != len(SEEDS) or len(set(names)) != len(SEEDS):
            raise ValueError("expected an export per seed")
        values[stage] = np.stack([values[n] for n in names])
    against = ("constant", "linear", "knn", "tree", "released", *groups)
    contrasts = {
        f"gain_over_{k}": estimate(ref, values[stop] - values[k]) for k in against if k != stop
    }
    return dict(
        split="development",
        diagnostic_only=True,
        frozen_primary=None,
        steps=stop,
        seeds=list(SEEDS.values()),
        panel_sha256=reference["panel_sha256"],
        controls_sha256=digest(checks),
        reports=reports,
        scores=summary,
        comparisons=contrasts,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--template", default="v2-10000")
    parser.add_argument("--stop", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    save(args.out, compare(args.root, read(args.reference), args.template, args.stop))
