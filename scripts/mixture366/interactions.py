"""Measure incremental held-out prediction from products of distinct feature contrasts."""

import numpy as np
from scipy.linalg import solve


def contrast(x, n):
    finite = x[:n][np.isfinite(x[:n])]
    unique = np.unique(finite)
    if len(unique) > 10:
        edges = np.unique(np.quantile(finite, np.arange(1, 8) / 8))
        raw = np.searchsorted(edges, x)
    else:
        raw = x
    raw = np.where(np.isfinite(x), raw, np.inf)
    levels, ids = np.unique(raw[:n], return_inverse=True)
    if len(levels) < 2:
        return None
    target = np.searchsorted(levels, raw)
    known = (target < len(levels)) & (levels[np.minimum(target, len(levels) - 1)] == raw)
    # Unit-length simplex codes. Unseen levels map to the zero vector.
    gram = np.where(target[:, None] == ids[None, :], 1.0, -1.0 / (len(levels) - 1))
    gram[~known] = 0
    return gram


def kernels(x, n):
    a = np.zeros((len(x), n))
    p = np.zeros_like(a)
    k = 0
    for col in x.T:
        term = contrast(col, n)
        if term is None:
            continue
        p += a * term
        a += term
        k += 1
    return a / max(k, 1), p / max(k * (k - 1) // 2, 1)


def probe(x, y, n, clf):
    if clf:
        labels = np.unique(y[:n])
        onehot = y[:, None] == labels
        target = np.column_stack([onehot, ~onehot.any(axis=1)]).astype(float)
    else:
        target = y.astype(float).reshape(-1, 1)
    target -= target[:n].mean(axis=0)
    base = np.square(target[n:]).sum()
    if not base or not np.isfinite(base):
        return dict(additive=None, pairwise=None, gain=None)

    def score(gram):
        # Center both design matrices using the context mean.
        centered = gram - gram[:n].mean(axis=0)
        centered -= centered.mean(axis=1, keepdims=True)
        weights = solve(centered[:n] + np.eye(n), target[:n], assume_a="pos")
        return float(1 - np.square(target[n:] - centered[n:] @ weights).sum() / base)

    a, p = kernels(x, n)
    first = score(a)
    both = score(a + p)
    return dict(additive=first, pairwise=both, gain=both - first)
