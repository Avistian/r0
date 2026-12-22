"""Exact integer shape probabilities for the variable-size curriculum candidates."""

import math

import numpy as np

from . import demand, observation


def _log_uniform(edges, lo, hi):
    return np.log(np.clip(edges, lo, hi) / lo) / math.log(hi / lo)


def _masses(cdf):
    # Round to nearest integer, then clip to the allowed range. Keep tail mass.
    return np.diff(np.concatenate(([0.0, 0.0], cdf, [1.0])))


def widths(recipe):
    if recipe == observation.RECIPE:
        # A conditional mask needs a driver and at least one other predictor.
        p = widths("C128")
        p[2] += p[1]
        p[1] = 0
        return p
    median, sigma, tail = {
        "M": (32, 1.1, 0.30),
        "L": (20, 0.9, 0.15),
        "C": (16, 0.8, 0.07),
        "C1024": (16, 0.8, 0.07),
        "C128": (16, 0.8, 0.07),
        "D": (14, 0.75, 0.06),
    }[recipe]
    edges = np.arange(1, 512) + 0.5
    scale = (np.log(edges) - math.log(median)) / (sigma * math.sqrt(2))
    normal = np.array([0.5 + 0.5 * math.erf(x) for x in scale])
    return _masses((1 - tail) * normal + tail * _log_uniform(edges, 8, 512))


def heights(recipe, cap):
    if recipe == observation.RECIPE:
        return heights("C128", cap)
    if cap not in demand.STAGES or recipe not in ("M", "L", "C", "C1024", "C128", "D"):
        raise ValueError("unknown stage law")
    edges = np.arange(1, cap) + 0.5
    if cap != 4096:
        return _masses(_log_uniform(edges, 400, cap))
    if recipe in ("C", "C1024", "C128", "D"):
        # Every class and every family uses the same law, including its tails.
        # Most weight lies above the shortest, refusal-heavy contexts.
        # Explicit alternative to C1024, applied before drawing a table of
        # any role. A difficult request is never resized after a refusal.
        lower = 128 if recipe == "C128" else 64
        share, upper = {
            "C128": (0.91, 1024),
            "C": (0.91, 768),
            "C1024": (0.91, 1024),
            "D": (0.94, 640),
        }[recipe]
        return _masses(
            0.02 * _log_uniform(edges, lower, 256)
            + share * _log_uniform(edges, 192, upper)
            + (0.98 - share) * _log_uniform(edges, 512, 4096)
        )
    share, short, long = {"M": (0.55, 2048, 1024), "L": (0.80, 1024, 512)}[recipe]
    return _masses(
        share * _log_uniform(edges, 64, short) + (1 - share) * _log_uniform(edges, long, 4096)
    )


def tilt(base, target):
    """Minimum KL adjustment to a one-dimensional discrete law at fixed mean."""
    p = np.asarray(base, dtype=np.float64)
    x = np.arange(len(p))
    indices = x[p > 0]
    if (
        not len(indices)
        or not indices[0] < target < indices[-1]
        or not np.isfinite(p).all()
        or np.any(p < 0)
    ):
        raise ValueError("unreachable target mean")
    u = (x - target) / (indices[-1] - indices[0])
    lo, hi = -64.0, 64.0
    for _ in range(48):
        beta = (lo + hi) / 2
        q = p * np.exp(u * beta)
        q /= q.sum()
        if (q * x).sum() < target:
            lo = beta
        else:
            hi = beta
    if not np.isclose((q * x).sum(), target, rtol=1e-10):
        raise ValueError("unresolved mean")
    return q
