"""Generate width, nonuniform missingness and skew supplements using disjoint sources."""

import argparse
import json
import os
import time
import warnings
from pathlib import Path

import numpy as np
from confirm import digest
from response import FAMILIES, N, native
from robust_draws import curved
from robust_report import save
from screen import observation
from upstream import install, produce

from r0.modules.generation import TrainingMixture, mixture_numeric


def shaped(x, i, mode):
    rng = np.random.default_rng([37205, i])
    x = x.astype(float, copy=True)
    cols = rng.permutation(x.shape[1])
    if mode == "narrow":
        return x[:, cols[: int(rng.integers(2, 5))]]
    z = mixture_numeric(x, N)
    if mode == "tail":
        for col in cols[: max(1, int(0.7 * len(cols)))]:
            if len(np.unique(x[:N, col])) > 10:
                x[:, col] = np.expm1(np.clip(z[:, col] * rng.uniform(0.5, 1.4), -6, 6))
        return x
    if mode != "masked":
        raise ValueError("unsupported transform")
    # Rows with high values on an observed driver share a higher risk of missing cells.
    selected = cols[1 : 1 + max(1, len(cols) // 2)]
    risk = 1 + 0.8 * np.tanh(z[:, cols[0]])
    rate = rng.choice([0.012, 0.055, 0.18, 0.5])
    mask = rng.random((len(x), len(selected))) < np.minimum(0.95, risk[:, None] * rate)
    x[:, selected] = np.where(mask, np.nan, x[:, selected])
    return x


def generate(o, j):
    root = o / f"shape{j}"
    raw = root / "native"
    raw.mkdir(parents=True)
    path = root / "probe.jsonl"
    with path.open("x") as h:
        for slot in range(120):
            i = 650400 + 120 * j + slot
            mode = ("narrow", "masked", "tail", "masked", "tail")[slot // 3 % 5]
            family = FAMILIES[1 + (slot // 3 + slot % 3) % 6]
            produce((raw, i))
            start = time.monotonic()
            info, x, y = native(root, i)
            x = shaped(x, i, mode)
            y = curved(x, y, i, family)
            table = TrainingMixture("reference", core="official").observe(i, x, y)
            r = observation(info, table, i, family, 0, start)
            r["operation"] = mode
            print(json.dumps(r, allow_nan=False), file=h, flush=True)
    save(root / "receipt.json", dict(records=digest(path)))
    print(j, flush=True)


if __name__ == "__main__":
    warnings.filterwarnings("ignore", message="X does not have valid feature names")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("first", type=int)
    p.add_argument("end", type=int)
    args = p.parse_args()
    if os.environ.get("PYTHONHASHSEED") != "0":
        p.error("set PYTHONHASHSEED=0")
    install(args.source.resolve())
    for j in range(args.first, args.end):
        generate(args.out, j)
