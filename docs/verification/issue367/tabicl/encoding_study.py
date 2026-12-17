"""Paired, task-balanced diagnostics on identical model inputs for the reference transformer."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean, median

import numpy as np
from context_study import ARMS, SEEDS, TASKS, read
from mixture367 import tabicl_panel as panel
from mixture367 import tabicl_stress as stress
from mixture367 import tabicl_train as train
from paired_audit import (
    audit_run,
    pair_inputs,
    samples,
    shared_parameters,
    specification,
    verify_reports,
)
from panel_study import development

SLICES = {
    "wide": lambda c: c["predictors"] > 64,
    "categorical": lambda c: c["categorical"],
    "numeric": lambda c: not c["categorical"],
    "missing": lambda c: c["missing"],
    "exact_tree": lambda c: not c["grouped_columns"],
    "grouped_tree": lambda c: bool(c["grouped_columns"]),
}


def skill(rows, part, controls):
    if part == "dev":
        return np.array(
            [
                panel.relative_skill(r["error"], c["simple"])
                for r, c in zip(rows, controls, strict=True)
            ]
        )
    field = "long" if part == "synthetic" else "loss"
    return np.array([panel.relative_skill(r[field], r["constant"]) for r in rows])


def breakdown(rows, controls):
    result = development(rows, controls)
    result["queries"] = sum(r["queries"] for r in rows)
    result["scores"] = {}
    for task in TASKS:
        group = [r for r in rows if r["task"] == task]
        if task == "regression":
            result["scores"][task] = dict(
                coverage90=fmean(r["coverage90"] for r in group),
                median_mae_over_rmse_constant=median(
                    r["mae"] / c["simple"]
                    for r, c in zip(rows, controls, strict=True)
                    if r["task"] == task
                ),
            )
        else:
            result["scores"][task] = {
                k: fmean(r[k] for r in group) for k in ("brier", "accuracy", "log_loss", "ece")
            }

    def summarize(mask):
        group = [(r, c) for r, c in zip(rows, controls, strict=True) if mask(c)]
        return dict(
            tables=len(group),
            wins_simple=sum(r["error"] < c["simple"] for r, c in group),
            wins_tree=sum(r["error"] < c["boosted_tree"] for r, c in group),
            skill=fmean(panel.relative_skill(r["error"], c["simple"]) for r, c in group),
            median_ratio_tree=median(r["error"] / c["boosted_tree"] for r, c in group),
        )

    result["slices"] = {name: summarize(mask) for name, mask in SLICES.items()}
    for task in TASKS:
        result["slices"][task] = summarize(lambda c, task=task: c["task"] == task)
    return result


def pooled(rows):
    if len(rows) != 384:
        raise ValueError("expected 384 transfer tables")
    result = {}
    for task in TASKS:
        group = [r for r in rows if r["task"] == task]
        values = {k: fmean(r[k] for r in group) for k in ("short", "long", "shuffled", "constant")}
        result[task] = dict(
            n=len(group),
            skill=fmean(panel.relative_skill(r["long"], r["constant"]) for r in group),
            wins_shuffled=sum(r["long"] < r["shuffled"] for r in group),
            wins_short=sum(r["long"] < r["short"] for r in group),
            **values,
        )
    source = {
        arm: fmean(panel.relative_skill(r["long"], r["constant"]) for r in rows if r["arm"] == arm)
        for arm in ARMS
    }
    return dict(macro=fmean(r["skill"] for r in result.values()), task=result, source=source)


def summarize(reports, controls):
    by_cell = panel.summarize(reports["panel"])
    return dict(
        dev=breakdown(reports["dev"], controls),
        synthetic=pooled(reports["synthetic"]),
        panel=dict(
            label_wins=sum(r["loss"] < r["shuffled"] for r in reports["panel"]),
            **{k: by_cell[k] for k in ("task", "family", "macro")},
        ),
    )


def bootstrap(rows, delta, part):
    """Keep both seeds together. Preserve task mass and the balanced mechanism cells."""
    if delta.shape != (2, len(rows)) or not np.isfinite(delta).all():
        raise ValueError("need finite differences on two matched seeds")
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row["task"], row.get("family")].append(i)
    rng = np.random.default_rng(36708)
    draws = np.zeros(10000)
    estimates = np.zeros(2)
    per_task = {}
    for task in TASKS:
        cells = [ids for (t, _), ids in groups.items() if t == task]
        expected = {"panel": len(panel.FAMILIES), "stress": len(stress.SIGNAL)}.get(part, 1)
        if len(cells) != expected:
            raise ValueError("incomplete paired comparison")
        pair = np.zeros(2)
        for ids in cells:
            x = delta[:, ids]
            pair += x.mean(1) / len(cells)
            select = rng.integers(len(ids), size=(len(draws), len(ids)))
            draws += x.mean(0)[select].mean(1) / (len(TASKS) * len(cells))
        per_task[task] = pair.tolist()
        estimates += pair / len(TASKS)
    return dict(
        gain=float(estimates.mean()),
        per_seed=estimates.tolist(),
        task=per_task,
        interval=np.quantile(draws, (0.025, 0.975)).tolist(),
        wins_each_seed=(delta > 0).sum(axis=1).tolist(),
        wins_both=int((delta.min(0) > 0).sum()),
    )


def difference(results, controls, start, end):
    answer = {}
    for part in ("panel", "synthetic", "dev"):
        records = results[start]["a"][part]
        contrasts = []
        for letter in SEEDS:
            before, after = results[start][letter], results[end][letter]
            pair_inputs(before, after)
            pair_inputs(results[start]["a"], after)
            contrasts.append(
                skill(after[part], part, controls) - skill(before[part], part, controls)
            )
        answer[part] = bootstrap(records, np.stack(contrasts), part)
    return answer


def locations(root, previous, letter, name, steps):
    prefix = f"{name}{steps if steps != 896 else ''}-{letter}"
    run = root / prefix
    parent = root / f"{name}-{letter}"
    if name == "rank":
        parent = previous / f"screen-{letter}"
        if steps == 896:
            run = parent
    return (
        run,
        parent if steps != 896 else None,
        {
            k: (
                previous / f"screen-{letter}-{k}.json"
                if name == "rank" and steps == 896 and k in ("synthetic", "panel")
                else root / f"{prefix}-{k}.json"
            )
            for k in ("dev", "private", "panel", "synthetic")
        },
    )


def analyze(root, previous, pool, steps, names):
    controls = read(previous / "reference.json")
    results = defaultdict(dict)
    summary = {}
    for letter, seed in SEEDS.items():
        rank = specification(seed, "rank", steps)
        plan, extra = samples(pool, rank)
        trunk = train.build(rank, "cpu").state_dict()
        for name in names:
            run, parent, paths = locations(root, previous, letter, name, steps)
            spec = specification(seed, name, steps)
            shared_parameters(spec, trunk)
            meta, parameters = audit_run(run, spec, plan, parent)
            reports = verify_reports(paths, meta, extra, controls)
            results[name][letter] = reports
            summary[f"{name}-{letter}"] = dict(
                weights=meta["fingerprint"],
                schedule=meta["schedule_sha256"],
                parameters=parameters,
                **summarize(reports, controls["rows"]),
            )
    contrasts = {
        f"{start}_to_{end}": difference(results, controls["rows"], start, end)
        for i, end in enumerate(names)
        for start in names[:i]
    }
    tree = [dict(c, error=c["boosted_tree"]) for c in controls["rows"]]
    return dict(
        diagnostic_only=True,
        steps=steps,
        seeds=list(SEEDS.values()),
        tree_including_six_grouped=development(tree, controls["rows"]),
        results=summary,
        comparisons=contrasts,
    )


def save(output, report):
    def rounded(x):
        if isinstance(x, dict):
            return {k: rounded(v) for k, v in x.items()}
        if isinstance(x, list):
            return [rounded(v) for v in x]
        return round(x, 8) if isinstance(x, float) else x

    encoded = json.dumps(rounded(report), separators=(",", ":"), allow_nan=False)
    with output.open("x") as stream:
        print(encoded, file=stream)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--names", nargs="+", default=["rank", "support", "pairs"])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    save(args.out, analyze(args.root, args.previous, args.pool, args.steps, args.names))
