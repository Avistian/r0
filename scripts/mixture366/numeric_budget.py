"""Exact random-subset regret for a fully enumerated finite development grid."""

import argparse
import csv
import json
from math import comb
from pathlib import Path

from confirm import digest
from effective import write_csv
from numeric_validation import FREEZE


def miss(n, k, m):
    """Probability that m distinct settings miss all k qualifying settings."""
    return comb(n - k, m) / comb(n, m)


def expected(scores, m):
    """Best score in a uniform subset of size m, with scores sorted descending."""
    n = len(scores)
    weight = m / n
    total = 0.0
    for j in range(n - m + 1):
        total += weight * scores[j]
        if j < n - m:
            weight *= (n - j - m) / (n - j - 1)
    return total


def run(root):
    path = root / "screen/leaderboard.csv"
    manifest = json.loads((FREEZE.parent / "review.json").read_bytes())
    if digest(path) != manifest["board"]:
        raise ValueError("unmatched development leaderboard")
    with path.open() as stream:
        scores = sorted([float(r["margin"]) for r in csv.DictReader(stream)], reverse=True)
    n = len(scores)
    rows = []
    for m in (1, 100, 250, 500, 623, 750, 1000, 1500, 2000, n):
        best = expected(scores, m)
        rows.append(
            dict(
                draws=m,
                pass_probability=1 - miss(n, sum(s >= 0 for s in scores), m),
                expected_margin_pp=100 * best,
                expected_regret_pp=100 * (scores[0] - best),
            )
        )
    write_csv(root / "budget.csv", rows)
    targets = []
    for gap in (0, 0.05, 0.1, 0.2, 0.3, 0.5, 1):
        k = sum(s >= scores[0] - gap / 100 for s in scores)
        m = next(j for j in range(1, n + 1) if miss(n, k, j) <= 0.05)
        targets.append(dict(gap_pp=gap, qualifying=k, draws_95=m))
    write_csv(root / "proximity.csv", targets)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    run(p.parse_args().root)
