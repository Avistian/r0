"""Recompute cell-balanced results and quantify paired differences across the same tasks."""

import argparse
import json
from pathlib import Path
from statistics import fmean

import numpy as np
from context_study import read
from mixture367 import tabicl_panel as panel
from mixture367.mixture_schedule import digest

NAMES = ("screen-a", "screen-b", "nominal-a", "nominal-b", "gpu")


def checked(report, weights):
    rows = report["rows"]
    ids = [r["identity"] for r in rows]
    if (
        report["version"] != panel.VERSION
        or report["panel_sha256"] != digest(ids)
        or report["fingerprint"] != weights
        or len(set(ids)) != len(ids)
        or report["summary"] != panel.summarize(rows)
    ):
        raise ValueError("invalid evaluation report")
    return rows


def development(rows, controls):
    if len(controls) != 48 or len({r["did"] for r in controls}) != 48:
        raise ValueError("incomplete controls")
    scores = []
    for r, c in zip(rows, controls, strict=True):
        if any(r[k] != c[k] for k in ("did", "task", "source_sha256", "split_sha256")):
            raise ValueError("unpaired development data")
        scores.append(panel.relative_skill(r["error"], c["simple"]))

    def aggregate(skip=None):
        return {
            task: fmean(v for i, v in enumerate(scores) if i != skip and rows[i]["task"] == task)
            for task in panel.TASKS
        }

    by_task = aggregate()
    loo = [fmean(aggregate(i).values()) for i in range(len(rows))]
    return dict(
        macro=fmean(by_task.values()),
        task=by_task,
        drop_one_range=[min(loo), max(loo)],
        wins_simple=sum(v > 0 for v in scores),
        tables=len(scores),
    )


def delta(results):
    def skill(rows):
        return np.array([panel.relative_skill(r["loss"], r["constant"]) for r in rows])

    x = np.stack([skill(results[f"nominal-{k}"]) - skill(results[f"screen-{k}"]) for k in "ab"])
    # Resample draws within every family and task. Keep the two seeds paired.
    cubes = x.reshape(2, len(panel.TASKS), len(panel.FAMILIES), panel.DRAWS)
    draws = cubes.mean(0).reshape(-1, panel.DRAWS)
    rng = np.random.default_rng(36707)
    bootstrap = np.zeros(10000)
    for cell in draws:
        idx = rng.integers(len(cell), size=(len(bootstrap), len(cell)))
        bootstrap += cell[idx].mean(1) / len(draws)
    return dict(
        macro=float(x.mean()),
        per_seed=x.mean(1).tolist(),
        interval=np.quantile(bootstrap, [0.025, 0.975]).tolist(),
        family=dict(zip(panel.FAMILIES, cubes.mean((0, 1, 3)).tolist(), strict=True)),
        task=dict(zip(panel.TASKS, cubes.mean((0, 2, 3)).tolist(), strict=True)),
    )


def analyze(root):
    controls = read(root / "reference.json")["rows"]
    summary, all_rows = {}, {}
    cells = {}
    for name in NAMES:
        dev = read(root / f"{name}-dev.json")
        raw = read(root / f"{name}-panel.json")
        rows = checked(raw, dev["fingerprint"])
        if (
            name == "gpu"
            and dev["fingerprint"] != read(root / "capacity.json")["measurement"]["fingerprint"]
        ):
            raise ValueError("GPU control changed")
        if all_rows:
            for a, b in zip(all_rows["screen-a"], rows, strict=True):
                if a["identity"] != b["identity"] or a["constant"] != b["constant"]:
                    raise ValueError("changed synthetic panel")
        all_rows[name] = rows
        stats = raw["summary"]
        cells[name] = [
            [
                round(stats["cells"][t][f][key], 8)
                for key in ("loss", "constant", "shuffled", "skill", "label_wins")
            ]
            for t in panel.TASKS
            for f in panel.FAMILIES
        ]
        summary[name] = dict(
            weights=dev["fingerprint"],
            development=development(dev["rows"], controls),
            label_wins=sum(r["loss"] < r["shuffled"] for r in rows),
            **{k: stats[k] for k in ("macro", "task", "family")},
        )
    return dict(
        version=panel.VERSION,
        panel_sha256=raw["panel_sha256"],
        diagnostic_only=True,
        results=summary,
        nominal_minus_original=delta(all_rows),
    ), dict(
        order=["loss", "constant", "shuffled", "skill", "label_wins"],
        tasks=panel.TASKS,
        families=panel.FAMILIES,
        cells=cells,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    args = parser.parse_args()
    scores, cells = analyze(args.runs)
    for name, result in (("balance", scores), ("cells", cells)):
        with (args.runs / f"{name}.json").open("x") as stream:
            print(
                json.dumps(result, allow_nan=False, indent=2 if name == "balance" else None),
                file=stream,
            )
