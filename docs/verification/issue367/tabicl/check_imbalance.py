"""Count minority-class exposure before and after the binary training intervention."""

import argparse
from pathlib import Path
from statistics import median

from context_study import read
from encoding_study import save
from mixture367 import nominal, tabicl_train
from mixture367.evaluate_arena import PANEL
from paper_learning import SEEDS, location, name

from r0.modules import comparison


def fraction(view):
    if view.task_type != "binary" or len(view.classes) != 2:
        raise ValueError("expected a binary problem")
    n = len(view.context_targets)
    first = view.context_targets.count(view.classes[0])
    return min(first, n - first) / n


def summarize(values):
    return dict(
        binary=len(values),
        median_minority_fraction=median(values),
        below_20pct=sum(v < 0.2 for v in values),
        below_10pct=sum(v < 0.1 for v in values),
        below_5pct=sum(v < 0.05 for v in values),
    )


def inspect(root, pool, letter):
    training = read(location(root, name(2500, letter)) / "schedule.json")["training"]
    pinned = read(root / f"treatments-{letter}.json")
    if len(training) != 10000 or tabicl_train.training_order(training) != pinned["training_order"]:
        raise ValueError("different training sources")
    prior = []
    added = []
    for pos, row in enumerate(training):
        if row["block"] not in range(86, 94):
            raise ValueError("unexpected held source")
        if row["task_type"] == "regression":
            continue
        view, labels = tabicl_train.sample(pool, row, 768, 256)
        if view.task_type == "binary":
            prior.append(fraction(view))
        else:
            revised, _ = nominal.binary_task(view, labels, pos)
            if revised.task_type == "binary":
                added.append(fraction(revised))
        if (pos + 1) % 500 == 0:
            print(
                f"seed={letter} slot={pos + 1} binary={len(prior)} added={len(added)}", flush=True
            )
    for policy, data in (("2500", prior), ("binary", prior + added)):
        if len(data) != pinned["inputs"][policy]["binary"]:
            raise ValueError("incorrect number of binary examples")
    return dict(
        seed=pinned["seed"],
        training_order=pinned["training_order"],
        original=summarize(prior),
        added=summarize(added),
        revised=summarize(prior + added),
    )


def counts(root, pool, tables):
    real = []
    for descriptor in comparison.arena_panel(PANEL):
        view = comparison.arena_table(tables, descriptor).episode.predictor_view()
        if view.task_type == "binary":
            real.append(fraction(view))
    if len(real) != 29:
        raise ValueError("incomplete development input inventory")
    return dict(
        diagnostic_only=True,
        development=summarize(real),
        training={k: inspect(root, pool, k) for k in SEEDS},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--tables", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    save(args.out, counts(args.root, args.pool, args.tables))
