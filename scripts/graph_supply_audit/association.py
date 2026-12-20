"""Measure how much of a held-out task or prior label is predictable from shape alone."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from graph_supply import observation, strata, variable

from . import report


def observations(groups):
    counts = defaultdict(Counter)
    for g in groups:
        n, f = g.rows, g.width
        cells = (n.bit_length() - 1, f.bit_length() - 1, 2 * f > n)
        for slot in g.slots:
            role, k, _ = strata.role(slot)
            counts["classification"][cells, bool(k)] += 1
            if k:
                counts["binary given classification"][cells, k == 2] += 1
                counts["high class count given classification"][cells, k >= 7] += 1
            for source in ("typed", "equal"):
                counts[source][cells, role == source] += 1
            for slice_name, applies in (("under 128", n < 128), ("wide and short", 2 * f > n)):
                if applies:
                    counts[f"typed or equal among {slice_name}"][
                        cells, role in ("typed", "equal")
                    ] += 1
    return counts


def totals(counts):
    return [sum(n for (c, t), n in counts.items() if t == k) for k in (False, True)]


def score(train, test):
    """Preregistered histogram. Prior odds removed. No access to held-out outcomes."""
    a, b = totals(train)
    n, m = totals(test)
    if not min(a, b, n, m):
        return None
    good = [0.0, 0.0]
    for (cell, label), count in test.items():
        margin = train[cell, True] * a - train[cell, False] * b
        good[int(label)] += count * (0.5 if margin == 0 else float((margin > 0) == label))
    return (good[0] / n + good[1] / m) / 2


def run(count, base=37901, *, recipe="L"):
    folds = [defaultdict(Counter), defaultdict(Counter)]
    rejected = []
    for i in range(count * 2):
        seed = base + i
        groups = variable.series(recipe, 10000, seed, calibrated=True)
        for label in ("independent", "assigned"):
            try:
                work = groups if label == "independent" else variable.assign(groups)
            except ValueError as exc:
                rejected.append(dict(seed=seed, kind=label, reason=str(exc)))
                continue
            for k, counts in observations(work).items():
                folds[int(i >= count)][label, k].update(counts)
    output = []
    train, test = folds
    for (label, k), counts in test.items():
        n, m = totals(counts)
        output.append(
            dict(
                sampler=label,
                target=k,
                train_tables=sum(totals(train[label, k])),
                held_out_tables=n + m,
                positive_fraction=m / (n + m),
                balanced_accuracy=score(train[label, k], counts),
            )
        )
    return output, rejected


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--per-fold", type=int, default=32)
    p.add_argument(
        "--recipe", choices=("L", "C", "D", "M", "C1024", "C128", observation.RECIPE), default="L"
    )
    args = p.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    data, failed = run(args.per_fold, recipe=args.recipe)
    report._write(args.out, "shape-cues", data)
    if failed:
        report._write(args.out, "assignment-refusals", failed)
    print("successful targets", len(data), "rejected schedules", len(failed))
