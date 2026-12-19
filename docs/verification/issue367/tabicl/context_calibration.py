"""An optimistic evaluation diagnostic. Never emit fitted mappings, weights or predictions."""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from context_outcomes import DOC, FIRST, LETTERS, original, read
from mixture367 import tabicl_queries
from mixture367.evaluate_arena import PANEL
from official_reference import no_network
from scipy.optimize import isotonic_regression

from r0.modules import comparison


def minimum(scores, truth):
    """Minimum squared error for a nondecreasing function with tied scores kept together."""
    if len(scores) != len(truth) or not len(scores) or not np.isfinite([scores, truth]).all():
        raise ValueError("invalid scalar observations")
    order = np.argsort(scores)
    values = np.asarray(scores)[order]
    y = np.asarray(truth, dtype=float)[order]
    first = np.flatnonzero(np.r_[True, np.diff(values) != 0])
    counts = np.diff(np.r_[first, len(y)])
    sums = np.add.reduceat(y, first)
    optimum = isotonic_regression(sums / counts, weights=counts)
    # Check the result independently by pooling neighboring violations.
    blocks = []
    for n, total in zip(counts, sums, strict=True):
        blocks.append((int(n), float(total)))
        while len(blocks) > 1 and blocks[-2][1] * blocks[-1][0] > blocks[-1][1] * blocks[-2][0]:
            right, b = blocks.pop()
            left, a = blocks.pop()
            blocks.append((left + right, a + b))
    fitted = np.repeat([s / n for n, s in blocks], [n for n, s in blocks])
    if not np.allclose(fitted, np.repeat(optimum.x, counts), rtol=1.0e-10, atol=1.0e-9):
        raise ValueError("independent optimum disagrees")
    return float(np.mean((fitted - y) ** 2))


def bounds(table, prediction):
    row, _ = tabicl_queries.dataset(table, None, saved=prediction)
    episode = table.episode
    view = episode.predictor_view()
    truth = episode.query_targets
    x = np.asarray(prediction["values"], dtype=float)
    if view.classes:
        y = np.eye(len(view.classes))[[view.classes.index(t) for t in truth]]
        logits = np.asarray(prediction["logits"], dtype=float)
        unscaled = np.exp((logits - logits.max(axis=1, keepdims=True)) / 0.9)
        temperature = float(np.square(y - unscaled / unscaled.sum(1, keepdims=True)).sum(1).mean())
        best = sum(minimum(v, z) for v, z in zip(x.T, y.T, strict=True))
    else:
        temperature = row["error"]
        best = minimum(x, truth) ** 0.5
    if best > row["error"] + 1.0e-10:
        raise ValueError("optimum worse than identity")
    return temperature, best


def audit(root, tables, path):
    cases = original(root)
    panel = comparison.arena_panel(PANEL)
    rows = read(DOC / "outcomes/errors.csv", FIRST)
    output = []
    for i, (spec, r) in enumerate(zip(panel, rows, strict=True), 1):
        table = comparison.arena_table(tables, spec)
        if table.episode.task_type != r["task"] or i != int(r["number"]):
            raise ValueError("unmatched dataset")
        item = dict(number=i, task=r["task"])
        for letter in LETTERS:
            _, predictions = cases["original_" + letter]
            temp, best = bounds(table, predictions[i - 1])
            item["temperature_" + letter] = temp
            item["monotone_" + letter] = best
        output.append(item)
    if len(output) != 48:
        raise ValueError("different panel")
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=output[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(output)


if __name__ == "__main__":
    if minimum([1, 1, 2, 3], [0, 2, 0, 4]) != np.mean(
        np.square(np.array([0, 2, 0, 4]) - [2 / 3, 2 / 3, 2 / 3, 4])
    ):
        raise ValueError("tied prediction fixture failed")
    sys.addaudithook(no_network)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "tables", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parsed = parser.parse_args()
    audit(parsed.root, parsed.tables, parsed.out)
