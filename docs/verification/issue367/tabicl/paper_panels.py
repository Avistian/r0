"""Audit label use on paired generator holdouts and independent mechanisms."""

import argparse
from pathlib import Path

import numpy as np
from compare_reference import digest
from context_study import read
from encoding_study import bootstrap, pooled, save
from mixture367 import tabicl_panel as panel
from noisy_study import verify as verify_noisy
from panel_study import checked
from paper_learning import SEEDS, name

DOC = Path(__file__).parent
KEYS = {
    "synthetic": ("task", "arm", "identity", "constant"),
    "panel": ("task", "family", "draw", "identity", "constant"),
}


def measure(rows, field, baseline="constant"):
    return np.array([panel.relative_skill(r[field], r[baseline]) for r in rows])


def linked(report, checkpoint, part, anchor):
    if checkpoint != report["fingerprint"] or (
        part != "synthetic" and not report["diagnostic_only"]
    ):
        raise ValueError("unmatched checkpoint")
    if part == "stress":
        return verify_noisy(report, anchor, checkpoint)
    if part == "panel":
        rows = checked(report, checkpoint)
        if report["panel_sha256"] != read(DOC / "balance.json")["panel_sha256"]:
            raise ValueError("mechanisms changed")
    else:
        rows = report["rows"]
        if (
            report["split"] != "validation"
            or [report[k] for k in ("start", "short", "long")] != [768, 768, 1024]
            or len(rows) != 384
            or len({r["identity"] for r in rows}) != 384
            or report["panel_sha256"]
            != read(DOC / "context-study.json")["synthetic"]["panel_sha256"]
            or report["spec"]["queries"] != 256
        ):
            raise ValueError("unexpected generator transfer inputs")
    if anchor:
        for x, y in zip(anchor["rows"], rows, strict=True):
            if any(x[k] != y[k] for k in KEYS[part]):
                raise ValueError("misaligned identities or baseline losses")
    return rows


def summary(data, rows, part):
    if part == "panel":
        by_cell = panel.summarize(rows)
        return dict(
            label_wins=sum(r["loss"] < r["shuffled"] for r in rows),
            **{k: by_cell[k] for k in ("macro", "family", "task")},
        )
    if part == "synthetic":
        return pooled(rows)
    return data["scores"]


def analyze(root, learning, steps, part):
    runs = learning["runs"]
    anchor = read(root / "tree-stress.json") if part == "stress" else None
    profiles = [896] if steps == 896 else [896, 2500]
    if part == "panel":
        profiles.insert(0, 0)
        if steps == 2500:
            profiles.append("snapshot")
    reports = {}
    scores = {}
    series = {}
    for size in profiles:
        for letter in SEEDS:
            label = name(size, letter)
            file = root / f"{label}-{part}.json"
            if size == 0:
                weights = runs[name(896, letter)]["initial"]
                file = root / label / "panel.json"
            elif size == "snapshot":
                weights = runs[name(2500, letter)]["snapshot"]["weights"]
            else:
                run = runs[label]
                weights = run["weights"]
            report = read(file)
            if (
                part == "synthetic"
                and report["schedule_sha256"] != runs[label]["exposure"]["schedule_sha256"]
            ):
                raise ValueError("different pretraining schedule")
            rows = linked(report, weights, part, anchor)
            if anchor is None:
                anchor = report
            series[size, letter] = rows
            scores[label] = summary(report, rows, part)
            reports[label] = digest(file)
    field = "loss" if part == "panel" else "long"

    def contrast(base, end, against=field):
        def values(stage, metric):
            baseline = f"{metric}_constant" if part == "stress" else "constant"
            return np.stack([measure(series[stage, k], metric, baseline) for k in SEEDS])

        delta = values(end, field) - values(base, against)
        return bootstrap(series[steps, "a"], delta, part)

    differences = {}
    if part != "stress":
        differences["gain_over_permuted_labels"] = contrast(steps, steps, "shuffled")
    if part != "panel":
        differences["gain_with_more_context"] = contrast(steps, steps, "short")
    else:
        differences["gain_from_step_zero"] = contrast(0, steps)
        if steps == 2500:
            differences["gain_since_snapshot"] = contrast("snapshot", steps)
    if steps == 2500:
        differences["gain_over_shorter"] = contrast(896, steps)
    return dict(
        split="validation",
        diagnostic_only=True,
        panel=part,
        steps=steps,
        seeds=list(SEEDS.values()),
        panel_sha256=anchor["panel_sha256"],
        reports=reports,
        scores=scores,
        comparisons=differences,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--learning", type=Path, required=True)
    parser.add_argument("--steps", type=int, choices=(896, 2500), required=True)
    parser.add_argument("--part", choices=("panel", "synthetic", "stress"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    save(args.out, analyze(args.root, read(args.learning), args.steps, args.part))
