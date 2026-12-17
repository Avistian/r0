"""Verify the paired training intervention, controls, mechanism checks and development scores."""

import argparse
import json
from pathlib import Path
from statistics import fmean, median

import numpy as np
from context_study import SEEDS, TASKS, contrast, read, table_values
from mixture367 import mixture_schedule as schedules
from mixture367.tabicl_reference import recipe
from mixture367.tabicl_transfer import load_run

from r0.modules import comparison

NAMES = ("screen", "nominal")


def compare_dev(panel, reference):
    if (
        reference["panel_sha256"] != panel["panel_sha256"]
        or reference["frozen_primary"] is not None
    ):
        raise ValueError("unexpected control panel")
    records = []
    for base, row in zip(reference["rows"], panel["rows"], strict=True):
        if any(row[k] != base[k] for k in ("did", "task", "source_sha256", "split_sha256")):
            raise ValueError("unmatched control inputs")
        records.append(dict(base, r0=row["error"]))
    if len(records) != 48:
        raise ValueError("incomplete learner results")
    scores = comparison.arena_summary(records)
    valid = [r for r in scores["datasets"] if r["skill"] is not None]
    loo = [
        comparison.arena_summary([r for r in records if r["did"] != v["did"]])["primary"]
        for v in valid
    ]
    keys = (*TASKS, "width_gt_64", "missing")
    return dict(
        diagnostic_primary=scores["primary"],
        drop_one_range=[min(loo), max(loo)],
        slices={k: scores["slices"][k]["mean_skill"] for k in keys},
        count=len(valid),
        median_skill=median(r["skill"] for r in valid),
        wins_simple=sum(r["r0"] < r["simple"] for r in records),
        wins_tree=sum(r["r0"] < r["boosted_tree"] for r in records),
        categorical_wins_simple=sum(r["categorical"] and r["r0"] < r["simple"] for r in records),
    )


def collect(root):
    reference = read(root / "reference.json")
    evidence = read(root / "paired-inputs.json")
    context = read(root / "context-study.json")
    results = {}
    for letter, seed in SEEDS.items():
        anchor = {part: read(root / f"long-{letter}-{part}.json") for part in ("dev", "synthetic")}
        (arm,) = evidence["seeds"][str(seed)]["plans"]
        paired = evidence["seeds"][str(seed)]["plans"][arm]
        original = read(root / f"screen-{letter}" / "schedule.json")
        for name in NAMES:
            run = f"{name}-{letter}"
            path = root / run
            _, plan, metadata = load_run(path)
            is_nominal = name == "nominal"
            expected = recipe(arm, seed, "nominal-v1" if is_nominal else None)
            assert metadata["spec"] == expected
            assert not metadata["extensions"]
            assert plan == (dict(original, observation="nominal-v1") if is_nominal else original)
            assert (
                metadata["schedule_sha256"]
                == paired[("nominal_" if is_nominal else "") + "schedule_sha256"]
            )
            for part in ("validation", "test"):
                assert schedules.digest(plan[part]) == evidence["held"][part]
            history = list(map(json.loads, (path / "metrics.jsonl").read_text().splitlines()))
            assert [r["step"] for r in history] == list(range(0, 897, 128))
            assert history[0] == json.loads(
                (root / f"long-{letter}" / "metrics.jsonl").read_text().splitlines()[0]
            )
            assert history[-1]["query_targets"] == 114688
            assert history[-1]["context_rows"] == 557056
            results[run] = dict(fingerprint=metadata["fingerprint"], history=history)
            for part in ("dev", "synthetic", "rules", "lookup"):
                row = read(root / f"{run}-{part}.json")
                assert row["fingerprint"] == metadata["fingerprint"]
                if part in ("rules", "lookup"):
                    results[run][part] = row["results"]
                    continue
                assert all(row[k] == v for k, v in metadata.items())
                panel = context["development" if part == "dev" else "synthetic"]
                assert row["panel_sha256"] == anchor[part]["panel_sha256"] == panel["panel_sha256"]
                fields = (
                    ("did", "source_sha256", "split_sha256", "task")
                    if part == "dev"
                    else ("identity", "arm", "task", "constant")
                )
                for a, b in zip(anchor[part]["rows"], row["rows"], strict=True):
                    if any(a[f] != b[f] for f in fields):
                        raise ValueError("different panel order or split")
                if part == "dev":
                    results[run]["controls"] = compare_dev(row, reference)
                else:
                    assert [row[k] for k in ("short", "long", "start")] == [96, 512, 768]
                results[run][part] = row["rows"]
    return results, reference


def summarize(results, reference):
    rng = np.random.default_rng(36703)
    comparisons = {}
    for part, field in (("dev", "error"), ("synthetic", "long")):
        for kind in ("all", "categorical", "numeric") if part == "dev" else ("all",):
            indices = [
                i
                for i, r in enumerate(reference["rows"])
                if kind == "all" or r["categorical"] == (kind == "categorical")
            ]
            paired = {}
            for task in TASKS:

                def group(
                    name, letter, task=task, kind=kind, part=part, field=field, indices=indices
                ):
                    rows = results[f"{name}-{letter}"][part]
                    if kind != "all":
                        rows = [rows[i] for i in indices]
                    return table_values(rows, field, task)

                if kind != "all" and not any(reference["rows"][i]["task"] == task for i in indices):
                    continue
                x, y = [np.stack([group(name, letter) for letter in SEEDS]) for name in NAMES]
                n = x.shape[1]
                draws = rng.integers(n, size=(10000, n))
                paired[task] = dict(
                    n=n, **contrast(x, y, part == "dev" and task == "regression", draws)
                )
            comparisons[part + "_" + kind] = paired
    report = {}
    for run, r in results.items():
        synth = r["synthetic"]

        def means(key, rows=synth):
            return [fmean(table_values(rows, key, t)) for t in TASKS]

        report[run] = dict(
            fingerprint=r["fingerprint"],
            controls=r["controls"],
            development=means("error", r["dev"]),
            synthetic=means("long"),
            shuffled=means("shuffled"),
            short=means("short"),
            step_0=r["history"][0]["metrics"],
            step_896=r["history"][-1]["metrics"],
        )
    results_by_test = {k: {name: r[k] for name, r in results.items()} for k in ("rules", "lookup")}
    return dict(
        order=TASKS,
        comparisons=comparisons,
        runs=report,
        control_protocol=reference["protocol"],
        frozen_primary=None,
    ), results_by_test


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    args = parser.parse_args()
    scores, tests = summarize(*collect(args.runs))
    for name, value in (("observations", scores), ("mechanisms", tests)):
        with (args.runs / f"{name}.json").open("x") as stream:
            print(json.dumps(value, indent=2, allow_nan=False), file=stream)
