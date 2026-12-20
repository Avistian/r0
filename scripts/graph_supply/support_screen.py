"""An optional #367 training-input check on labeled support alone.

See the separate reference under docs/verification/issue367/tabicl/binary_signal.py.
A rejection requires two high held-out scores. The last slice and its shuffled
control contribute evidence only. They never influence selection.
"""

import hashlib
from dataclasses import dataclass

import numpy as np

VERSION = "support-screen-367-v1"
_MIN_LEAF = 8


@dataclass(frozen=True)
class _Split:
    prior: float
    column: int
    left: float
    right: float
    threshold: float | None = None
    rates: dict | None = None

    def predict(self, x):
        z = x[:, self.column]
        if self.threshold is None:
            return np.where(np.isnan(z), self.left, self.right)
        if self.rates is not None:
            z = np.asarray([self.rates.get(v, np.nan) for v in z])
        return np.where(
            np.isnan(z), self.prior, np.where(z <= self.threshold, self.left, self.right)
        )


def _fit(x, y, levels):
    """Match the reference's first strict best gain, including missingness splits."""
    p = float(y.mean())
    best = _Split(p, 0, p, p)
    gain = 0.0
    for j, cardinality in enumerate(levels):
        col = x[:, j]
        valid = ~np.isnan(col)
        n = int(valid.sum())
        m = len(y) - n
        if min(n, m) >= _MIN_LEAF:
            low, high = y[~valid].mean(), y[valid].mean()
            improvement = m * (low - p) ** 2 + n * (high - p) ** 2
            if improvement > gain:
                gain, best = improvement, _Split(p, j, low, high)
        if n < 2 * _MIN_LEAF:
            continue
        z, response = col[valid], y[valid]
        rates = None
        if cardinality:
            unique, ids, counts = np.unique(z, return_inverse=True, return_counts=True)
            probs = np.bincount(ids, weights=response) / counts
            rates = dict(zip(unique, probs, strict=True))
            z = probs[ids]
        order = np.argsort(z, kind="stable")
        sorted_z = z[order]
        cutoffs = np.flatnonzero(sorted_z[:-1] < sorted_z[1:]) + 1
        sizes = cutoffs[(cutoffs >= _MIN_LEAF) & (cutoffs <= n - _MIN_LEAF)]
        if not len(sizes):
            continue
        totals = np.cumsum(response[order])
        ones = totals[sizes - 1]
        a, b = ones / sizes, (totals[-1] - ones) / (n - sizes)
        gains = sizes * (a - p) ** 2 + (n - sizes) * (b - p) ** 2
        k = int(gains.argmax())
        if gains[k] > gain and a[k] != b[k]:
            i = sizes[k]
            lo, hi = sorted_z[i - 1 : i + 1]
            mid = lo / 2 + hi / 2
            gain = gains[k]
            best = _Split(p, j, a[k], b[k], mid if lo <= mid < hi else lo, rates)
    return best


def _skill(split, prior, x, y):
    baseline = float(np.sum(np.square(np.eye(2)[y.astype(int)] - prior)) / len(y))
    loss = float(2 * np.mean((split.predict(x) - y) ** 2))
    if not np.isfinite(loss + baseline) or baseline <= 0:
        raise ValueError("invalid binary shortcut score")
    scale = max(loss, baseline)
    a, b = loss / scale, baseline / scale
    return (b - a) / (a + b)


def decide(x, y, levels, *, classes, slot, address):
    if (
        y.ndim != 1
        or x.shape != (len(y), len(levels))
        or not 96 <= len(y) <= 3072
        or not np.isfinite(y).all()
        or np.isinf(x).any()
    ):
        raise ValueError("invalid labeled support")
    if classes not in (0, 2):
        return dict(screen="not_scored")
    key = hashlib.sha256(f"signal-v1:{slot}:{address}".encode()).digest()
    rng = np.random.default_rng([36776, int.from_bytes(key[:8], "big")])
    ids = rng.permutation(len(y))[: 3 * (len(y) // 3)].reshape(3, -1)
    keep = dict(screen="retained")
    if classes == 0:
        if np.unique(y[ids]).size <= 2:
            return dict(screen="two_level", confirmation=False, shuffled=None)
        return keep
    if not np.isin(y, (0, 1)).all():
        raise ValueError("invalid binary labels")
    n = 3 * ids.shape[1] // 5
    # Match the diagnostic's reduction precision on these two small fits only.
    y = np.asarray(y, dtype=np.float64)
    first = None
    for fold in ids[:2]:
        fit, test = fold[:n], fold[n:]
        counts = np.bincount(y[fit].astype(int), minlength=2)
        if not counts.all():
            return keep
        split = _fit(x[fit].astype(np.float64), y[fit], levels)
        prior = counts / n
        if _skill(split, prior, x[test], y[test]) < 0.8:
            return keep
        if first is None:
            first = split, prior
    rule, prior = first
    held = ids[2]
    control = np.random.default_rng([36798, slot]).permutation(y[held])
    return dict(
        screen="simple",
        confirmation=_skill(rule, prior, x[held], y[held]) >= 0.8,
        shuffled=_skill(rule, prior, x[held], control),
    )
