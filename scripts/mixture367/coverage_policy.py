"""Separate, deterministic graph requests for gaps in the #367 development draw."""

from dataclasses import dataclass

import numpy as np

from . import training_windows

BASE = 20000
N = 3072
RANGES = ((2, 4), (5, 24), (25, 64), (65, 256))
TASKS = ("binary", "multiclass", "regression")
VERSION = "coverage-367-v1"


@dataclass(frozen=True)
class Request:
    slot: int
    attempt: int
    seed: int
    task: str
    classes: int
    width: int
    quarters: int
    levels: tuple[int, ...]
    band: int
    mode: str
    rate: float
    rare: bool
    hard: bool


def request(index, attempt):
    """Repeat one 96-position factorial design at disjoint random addresses."""
    if (
        type(index) is not int
        or type(attempt) is not int
        or not (0 <= index < 80000 and 0 <= attempt < 256)
    ):
        raise ValueError("invalid supplementary address")
    slot = BASE + index
    seed = 604000000 + slot * 256 + attempt
    block, cell = divmod(index, 24)
    band = cell // 6
    masked = (cell // 3) % 2
    task = cell % 3
    k = (block + band + masked + task) % 4
    rng = np.random.default_rng([36777, slot])
    low, high = RANGES[band]
    if band == 3:
        low, high = (150, 192) if (block + masked + task) % 4 == 0 else (85, 128)
    width = int(rng.integers(low, high + 1))
    # Keep one continuous predictor in tiny discrete spaces.
    q = 4 if k == 3 and band >= 2 and (masked + task) % 2 else k
    nc = 0 if q == 0 else max(1, width * q // 4)
    levels = [int(j) for j in rng.integers(2, 10, nc)]
    if q >= 2:
        levels[0] = int(rng.integers(10, 33))
    if q >= 3 and nc >= 2:
        levels[1] = int(rng.choice((64, 128, 192, 320)))
    levels.extend([0] * (width - nc))
    rng.shuffle(levels)
    mode = "none"
    rate = 0.0
    if masked:
        mode = "conditional" if (block + task) % 2 else "random"
        rate = (0.004, 0.025, 0.1, 0.26)[(block + task + 2 * band) % 4]
    return Request(
        slot,
        attempt,
        seed,
        TASKS[task],
        (2, 3 + (block + band * 2 + masked) % 8, 0)[task],
        width,
        q,
        tuple(levels),
        band,
        mode,
        rate,
        task == 0 and (k + band + masked * 2 + block // 4) % 4 < 2,
        task == 2 and k == (band + 2 * masked + block // 4) % 4,
    )


def mask(values, levels, mode, rate, seed):
    """Sample missingness independently or conditioned on one fully visible feature."""
    if values.shape != (4096, len(levels)) or len(levels) < 2 or not np.isfinite(values).all():
        raise ValueError("unexpected finite graph shape")
    if mode == "none" and rate == 0:
        return values
    if mode not in ("random", "conditional") or not 0 < rate <= 0.35:
        raise ValueError("unknown missingness policy")
    rng = np.random.default_rng([36778, seed])
    result = values.copy()
    draws = rng.random(values.shape, dtype=np.float32)
    if mode == "random":
        result[draws < rate] = np.nan
        return result
    numeric = np.flatnonzero(np.asarray(levels) == 0)
    driver = int(rng.choice(numeric if len(numeric) else len(levels)))
    column = values[:, driver]
    # Empirical mid-ranks use only the labels' feature rows. Ties share one rate.
    ordered = np.sort(column[:N])
    ranks = (
        np.searchsorted(ordered, column, "left") + np.searchsorted(ordered, column, "right")
    ) / (2 * N)
    if rng.integers(2):
        ranks = 1 - ranks
    probabilities = rate * (0.2 + 1.6 * ranks[:, None])
    missing = draws < probabilities
    missing[:, driver] = False
    result[missing] = np.nan
    return result


def splits(seed):
    """Two separate context samples for choosing difficulty and checking it again."""
    ids = np.random.default_rng([36779, seed]).permutation(N)
    return ids[:1024], ids[1024:2048]


def hard_enough(value):
    return 0.02 <= value < 0.15


def rare_enough(labels):
    if len(labels) != N or set(np.unique(labels)) != {0, 1}:
        raise ValueError("expected a binary context")
    # At most 612 minority examples gives at most 153 in each training support.
    count = int(np.sum(labels))
    return 32 <= min(count, N - count) <= 612


def diverse(x, labels, classes):
    if len(x) != N or x.ndim != 2:
        raise ValueError("expected the labeled feature matrix only")
    clean = np.array(x, dtype=np.float32, order="C", copy=True)
    clean[clean == 0] = 0
    clean[np.isnan(clean)] = np.nan
    rows = clean.view(np.dtype((np.void, clean.shape[1] * clean.itemsize))).ravel()
    unique, ids = np.unique(rows, return_inverse=True)
    return len(unique) >= 1536 and all(
        np.unique(ids[part]).size >= 384 for part in training_windows.partition(labels, classes)
    )
