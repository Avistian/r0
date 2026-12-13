"""Extend the pinned local feature audit after selection, preserving the original 20."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from concentrated import load
from confirm import digest
from effective import write_csv
from extra_real import SEEDS, compare
from joint_validation import checked
from local_extension import SOURCES, TRAIN_SHA, inputs
from paired_breadth import decisions
from paired_report import csv_rows
from report import TASKS
from robust_report import save

RESULTS = (
    Path(__file__).resolve().parents[2] / "docs/verification/issue366/search/strata/paired-results"
)
PROFILES = {"native": "baseline", "primary": "primary", "nine": "nine", "control": "control"}
RECIPE = "e1feb6564b924bcb94a39b8fa75eb656c872f22059505921deffab4a2fcb8d3f"


def cohorts(task, original, extra):
    if set(original).intersection(extra):
        raise ValueError("table overlap")
    additions = {k: v for k, v in extra.items() if k != "ogbn-arxiv"}
    groups = dict(original=original, extension=additions, combined={**original, **additions})
    if task == TASKS[0]:
        groups["stress"] = {"ogbn-arxiv": extra["ogbn-arxiv"]}
    return groups


def panel(job):
    o, w, j, tables, index = job
    offsets, panels, raw = checked(o / f"bank{j}", w, j)
    shared = [r for part in load(o, j) for r in part]

    def verified(file):
        key = f"paired{j}/{file}"
        if digest(o / key) != index[key]:
            raise ValueError("changed paired evidence")
        return o / key

    chosen = {}
    for name in ("primary", "nine", "control"):
        bank = raw["breadth"] if name == "control" else shared
        rows = decisions(bank, csv_rows(verified(f"{name}-delivery.csv")))
        group = sorted([r for r in rows if r["delivered"]], key=lambda r: r["address"])
        if len({r["identity"] for r in group}) != 1008:
            raise ValueError("unmatched delivery")
        chosen[name] = group
    records = []
    details = []
    for seed, (a, b) in zip(offsets, panels, strict=True):
        original = json.loads(verified(f"{seed}-real20.json").read_bytes())
        if [len(original[t]) for t in TASKS] != [17, 3]:
            raise ValueError("changed local panel")
        pools = dict(anchor=a, baseline=b, best=chosen["control"], **chosen)
        for task in TASKS:
            counts = compare(pools, task, tables[task])
            groups = cohorts(task, original[task], counts["by_table"])
            for name, group in groups.items():
                scores = {p: sum(r["hits"][k] for r in group.values()) for p, k in PROFILES.items()}
                records.append(
                    dict(
                        block=j,
                        seed=seed,
                        task=task,
                        group=name,
                        matched=counts["matched"],
                        n=len(group),
                        **scores,
                    )
                )
            for key, entry in counts["by_table"].items():
                details.append(
                    dict(
                        block=j,
                        seed=seed,
                        name=key,
                        **{p: entry["hits"][k] for p, k in PROFILES.items()},
                    )
                )
    return records, details


def summarize(rows):
    samples = np.random.default_rng(38471).integers(0, 16, size=(20000, 16))
    summary = []
    delta = []
    for task, group in sorted({(r["task"], r["group"]) for r in rows}):
        rr = [r for r in rows if r["task"] == task and r["group"] == group]
        if len(rr) != 32 or len({r["seed"] for r in rr}) != 32 or len({r["n"] for r in rr}) != 1:
            raise ValueError("unpaired references")
        identity = dict(task=task, group=group, tables=rr[0]["n"])
        summary.append(dict(**identity, **{p: sum(r[p] for r in rr) / 3200 for p in PROFILES}))
        for against in ("native", "nine", "control"):
            ds = []
            for j in range(48, 64):
                pair = [r["primary"] - r[against] for r in rr if r["block"] == j]
                if len(pair) != 2:
                    raise ValueError("missing inventory")
                ds.append(sum(pair))
            x = np.asarray(ds) / 200
            low, high = np.quantile(x[samples].mean(axis=1), [0.025, 0.975])
            delta.append(
                dict(
                    **identity,
                    against=against,
                    mean=round(x.mean(), 7),
                    wins=int((x > 0).sum()),
                    ties=int((x == 0).sum()),
                    losses=int((x < 0).sum()),
                    low=round(low, 7),
                    high=round(high, 7),
                )
            )
    return summary, delta


def run(args):
    o = args.root
    receipts = o / "paired-reserved-summary/sources.json"
    expected = json.loads((RESULTS / "decisions.json").read_bytes())["files"]["sources.json"]
    if digest(receipts) != expected or digest(RESULTS / "recipe.json") != RECIPE:
        raise ValueError("changed paired freeze")
    index = json.loads(receipts.read_bytes())
    tables = inputs(args.sklearn_data, args.plotly_data, args.lab_data)
    args.out.mkdir()
    rows = []
    detail = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for main, extra in pool.map(
            panel, [(o, args.numeric, j, tables, index) for j in range(48, 64)]
        ):
            print(main[0]["block"], flush=True)
            rows.extend(main)
            detail.extend(extra)
    for name in PROFILES:
        prior = {int(r["seed"]): r for r in csv_rows(RESULTS / f"{name}-panels.csv")}
        for r in rows:
            if r["group"] == "original":
                column = "clf_local" if r["task"] == TASKS[0] else "reg_local"
                if abs(float(prior[r["seed"]][column]) - r[name] / 100) > 1e-8:
                    raise ValueError("changed 20-table comparison")
    summary, delta = summarize(rows)
    means = []
    for key, (task, n, width, _, _) in SOURCES.items():
        rr = [r for r in detail if r["name"] == key]
        if len(rr) != 32 or len({r["seed"] for r in rr}) != 32:
            raise ValueError("incomplete table")
        means.append(
            dict(
                name=key,
                task=TASKS[task],
                rows=n,
                width=width,
                **{p: sum(r[p] for r in rr) for p in PROFILES},
            )
        )
    for name, records in [
        ("panels", rows),
        ("hits", detail),
        ("tables", means),
        ("summary", summary),
        ("differences", delta),
    ]:
        write_csv(args.out / f"{name}.csv", records)
    save(
        args.out / "sources.json",
        dict(
            recipe=RECIPE,
            paired_sources=expected,
            sources=SOURCES,
            train_sha=TRAIN_SHA,
            draws=len(SEEDS),
            files={f.name: digest(f) for f in sorted(args.out.glob("*.csv"))},
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "numeric", "sklearn_data", "plotly_data", "lab_data", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--workers", type=int, default=2)
    run(p.parse_args())
