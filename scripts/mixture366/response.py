"""Experimental structural response functions. No held-out scores enter generation."""

import hashlib
import json
from pathlib import Path

import numpy as np
from measure import mixture_numeric
from upstream import PIN

from r0.modules.generation import TrainingMixture

N = 614
FAMILIES = (
    "graph-augmented",
    "additive",
    "quadratic",
    "periodic",
    "soft-routing",
    "partition",
    "factor",
)
# branch strength from native Y, noise standard deviation, missing-table chance
SETTINGS = ((0.45, 0.18, 0.35), (0.22, 0.09, 0.15), (0.10, 0.04, 0.05))


def native(root, index, rows=1024, context=N):
    stem = Path(root) / "native" / f"{index:05d}"
    info = json.loads(stem.with_suffix(".json").read_bytes())
    if (
        info["index"] != index
        or info.get("rows", 1024) != rows
        or info.get("context", N) != context
        or info["source"] != PIN
        or info["seed"] != 3660000 + index
        or info["regression"] != (index % 3 == 0)
        or info["width"] != (8, 16, 32, 64)[index % 4]
    ):
        raise ValueError("unexpected upstream address")
    with np.load(stem.with_suffix(".npz"), allow_pickle=False) as data:
        x, y = data["x"], data["y"]
    if (
        x.shape != (rows, info["active"])
        or y.shape != (rows,)
        or hashlib.sha256(x.tobytes() + y.tobytes()).hexdigest() != info["sha256"]
    ):
        raise ValueError("bank digest mismatch")
    return info, x, y


def factors(rng, width, rows=1024, context=N):
    # Independent factor model with sparse loadings and mixed discrete columns.
    count = int(rng.integers(2, max(3, width // 2 + 1)))
    z = rng.standard_normal((rows, count))
    x = z[:, rng.integers(count, size=width)] + rng.uniform(0.25, 2) * rng.normal(
        size=(rows, width)
    )
    x = mixture_numeric(x, context)
    fraction = rng.beta(0.8, 0.8)
    for col in x.T:
        if rng.random() < fraction:
            levels = int(rng.integers(2, 11))
            col[:] = np.searchsorted(
                np.quantile(col[:context], np.sort(rng.random(levels - 1))), col
            )
        elif rng.random() < 0.6:
            col[:] = np.expm1(rng.uniform(0.15, 0.8) * col)
    return x


def response(x, y, index, family, setting, context=N):
    """Fit transforms and thresholds on context. Query targets only affect their own row."""
    if family not in FAMILIES or setting not in range(len(SETTINGS)):
        raise ValueError("unsupported response")
    rng = np.random.default_rng([36602, index, FAMILIES.index(family)])
    native_weight, noise, missing = SETTINGS[setting]
    clf = index % 3 != 0
    if family == "graph-augmented" and not clf:
        return x, y
    x = (
        factors(rng, (8, 16, 32, 64)[index % 4], len(x), context)
        if family == "factor"
        else x.astype(float, copy=True)
    )
    z = np.tanh(mixture_numeric(x, context) * 0.8)
    # Choose several varying coordinates without inspecting their relation to Y.
    spread = z[:context].std(0)
    pool = np.flatnonzero(spread >= np.median(spread))
    ids = rng.choice(pool, size=4, replace=len(pool) < 4)
    a, b, c, d = (z[:, ids] * rng.choice([-1, 1], 4)).T
    signal = a + 0.65 * b + 0.35 * c + 0.2 * d
    if family == "graph-augmented":
        # Preserve a native graph effect without treating nominal IDs as ordered.
        signal += native_weight * rng.uniform(-1, 1, 10)[y.astype(int)]
    elif family == "quadratic":
        signal += 1.2 * b * c - 0.8 * d**2
    elif family == "periodic":
        signal += 0.65 * np.sin(4 * a + 2 * b)
    elif family == "soft-routing":
        signal += 0.85 * np.tanh(4 * c) * (a - b)
    elif family == "partition":
        signal += 0.9 * np.where(c > 0, np.sign(b), np.sign(d))
    elif family == "factor":
        signal += 0.75 * np.sin(3 * c) * b
    signal += noise * rng.normal(size=len(signal))
    if clf:
        k = int(rng.integers(2, 11))
        edges = np.quantile(signal[:context], np.arange(1, k) / k)
        target = rng.permutation(k)[np.searchsorted(edges, signal)]
    else:
        target = signal
    if family != "graph-augmented" and rng.random() < missing:
        x[rng.random(x.shape) < rng.uniform(0.01, 0.08)] = np.nan
    return x, target


def draw(root, index, family, setting, rows=1024, context=N):
    info, x, y = native(root, index, rows, context)
    if family != "native":
        x, y = response(x, y, index, family, setting, context)
    plan = TrainingMixture("reference", core="official", rows=rows, context=context)
    return info, plan.observe(index, x, y)
