"""Check synthetic transfer on graphs where no query features repeat a labeled row."""

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from context_study import TASKS
from diverse_graph import coverage, enough
from encoding_study import save
from graph_contrast import matched
from mixture367 import tabicl_train, training_windows
from official_reference import no_network
from row_matches import measure
from score_graphs import description


def imbalanced(task, labels):
    if task != "binary":
        return False
    counts = Counter(labels)
    if len(counts) != 2:
        raise ValueError("missing binary classes")
    return 5 * min(counts.values()) < len(labels)


def inspect(root, tasks, anchor):
    observed = []
    for (row, req), target in zip(tasks, anchor, strict=True):
        info = description(row, req)
        if any(target[k] != expected for k, expected in info.items()):
            raise ValueError("different scored graph")
        inputs, truth = tabicl_train.sample(root / "graph-held", row, 3072, 1024)
        counts = coverage(inputs)
        view, labels = next(training_windows.views(inputs, truth, [info["window"]]))
        result = measure(view, labels)
        categories = sum(f.kind == "categorical" for f in view.features)
        if (
            view.task_type != req.task
            or len(view.classes) != req.classes
            or categories != target["category_columns"]
            or result["distinct"] != counts[1 + info["window"]]
            or result["queries"] != 256
        ):
            raise ValueError("different held graph features or window")
        observed.append(
            dict(
                task=req.task,
                categorical=bool(categories),
                imbalanced=imbalanced(req.task, view.context_targets),
                diverse=enough(counts),
                matches=result["matches"],
                unanimous=result["unanimous_correct"],
            )
        )
    return observed


def subset(examples, values, *, category):
    """Resample graphs within task, with all methods and seeds paired within graph."""
    if (
        values.ndim != 2
        or values.shape[0] not in (1, 2)
        or values.shape[1] != len(examples)
        or not np.isfinite(values).all()
    ):
        raise ValueError("need matched graph scores")
    rng = np.random.default_rng(36780)
    draws = np.zeros(10000)
    scores = {}
    count = 0
    for task in TASKS:
        indices = [
            i
            for i, row in enumerate(examples)
            if row["task"] == task and not row["matches"] and (not category or row["categorical"])
        ]
        if not indices:
            raise ValueError("missing task in clean graph subset")
        group = values[:, indices]
        count += len(indices)
        scores[task] = group.mean(1)
        draws += rng.choice(group.mean(0), size=(len(draws), len(indices))).mean(1)
    per_seed = np.stack(list(scores.values())).mean(0)
    return dict(
        tables=count,
        per_seed=per_seed.tolist(),
        mean=float(per_seed.mean()),
        interval=np.quantile(draws / len(TASKS), [0.025, 0.975]).tolist(),
        task={k: float(v.mean()) for k, v in scores.items()},
    )


def inventory(rows):
    return dict(
        tables=len(rows),
        tasks=Counter(r["task"] for r in rows),
        categorical=sum(r["categorical"] for r in rows),
        matched_queries=sum(r["matches"] for r in rows),
        unanimous_correct=sum(r["unanimous"] for r in rows),
    )


def summarize(rows, data, rare):
    skill = data["typed"]
    drop = skill - data["shuffled"]
    novel = [i for i in rare if not rows[i]["matches"]]
    if not novel:
        raise ValueError("no unmatched minority graphs")
    return dict(
        no_matches=subset(rows, skill, category=False),
        categorical_no_matches=subset(rows, skill, category=True),
        shuffle_drop_no_matches=subset(rows, drop, category=True),
        minority_categorical=dict(
            skill=skill[:, rare].mean(1).tolist(),
            shuffle_drop=drop[:, rare].mean(1).tolist(),
            no_matches=skill[:, novel].mean(1).tolist(),
            shuffle_drop_no_matches=drop[:, novel].mean(1).tolist(),
        ),
    )


def compare(root, labels):
    tasks, receipt, files, anchor, scores = matched(root, labels)
    rows = inspect(root, tasks, anchor)
    rare = [i for i, row in enumerate(rows) if row["categorical"] and row["imbalanced"]]
    if not rare or len(rows) != 192:
        raise ValueError("different development population")
    groups = dict(
        all=inventory(rows),
        low_diversity=inventory([r for r in rows if not r["diverse"]]),
        no_matches=inventory([r for r in rows if not r["matches"]]),
        minority_categorical=inventory([rows[i] for i in rare]),
        minority_no_matches=inventory([rows[i] for i in rare if not rows[i]["matches"]]),
    )
    summary = {k: summarize(rows, d, rare) for k, d in scores.items()}
    paired = {}
    for family, data in scores.items():
        if family.endswith("-typed"):
            for name in ("10000", "codes"):
                other = family.removesuffix("typed") + name
                if other in scores:
                    delta = {k: x - scores[other][k] for k, x in data.items()}
                    paired[family + "-minus-" + name] = summarize(rows, delta, rare)
    return dict(
        split="synthetic development",
        diagnostic_only=True,
        receipt_sha256=receipt,
        reports=files,
        groups=groups,
        summary=summary,
        paired=paired,
    )


if __name__ == "__main__":
    sys.addaudithook(no_network)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--families", nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    save(args.out, compare(args.root, args.families))
