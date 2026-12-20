"""Recover the fixed retained-activation coefficients directly from shapes.csv."""

import csv
import hashlib
import sys
from pathlib import Path

import numpy as np


def fit(source):
    raw = Path(source).read_bytes()
    if (
        hashlib.sha256(raw).hexdigest()
        != "1ba48c6660c3c1e937a3a23c981167a2c332551cb44ad0f6422ab2bbd41ad7dc"
    ):
        raise ValueError("unrecognized shape measurements")
    trials = list(csv.DictReader(raw.decode().splitlines()))
    measured = [
        r
        for r in trials
        if r["status"] == "complete" and int(r["rows"]) * int(r["width"]) <= 2100000
    ]
    if len(measured) != 130 or sum(r["classification"] == "False" for r in measured) != 65:
        raise ValueError("incomplete retained calibration")
    data = np.array(
        [
            [float(r[k]) for k in ("rows", "width", "batch", "peak_gib")]
            + [r["classification"] == "False"]
            for r in measured
        ]
    )
    n, f, b, y, reg = data.T
    # Heads have separate intercepts and row terms, with shared feature and cell costs.
    X = np.column_stack([np.ones(len(n)), n * b, f * b, n * f * b, reg, n * b * reg])
    weights, _, rank, _ = np.linalg.lstsq(X, y, rcond=None)
    w = weights[:4].copy()
    w[:2] += weights[4:]
    rounded = np.array([round(w[0], 2), round(w[1], 8), round(w[2], 7), round(w[3], 9)])
    if rank != 6 or not np.array_equal(rounded, [0.38, 0.00030592, 0.0023992, 0.000017364]):
        raise ValueError("retained memory coefficients changed")
    errors = X[:, :4] @ rounded - y
    print("regression coefficients", rounded)
    print("minimum and maximum signed GiB error over 130 cases", errors.min(), errors.max())
    print("completed tiled and OOM trials excluded", len(trials) - len(measured))


if __name__ == "__main__":
    fit(sys.argv[1])
