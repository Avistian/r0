"""Exact integer shape probabilities from the two proposed variable-size curricula."""

import math

import numpy as np

from . import demand


def _log_uniform(edges, lo, hi):
    return np.log(np.clip(edges, lo, hi) / lo) / math.log(hi / lo)


def _masses(cdf):
    # Round to nearest integer, then clip to the allowed range. Keep tail mass.
    return np.diff(np.concatenate(([0.0, 0.0], cdf, [1.0])))


def widths(recipe):
    median, sigma, tail = {"M": (32, 1.1, 0.30), "L": (20, 0.9, 0.15)}[recipe]
    edges = np.arange(1, 512) + 0.5
    scale = (np.log(edges) - math.log(median)) / (sigma * math.sqrt(2))
    normal = np.array([0.5 + 0.5 * math.erf(x) for x in scale])
    return _masses((1 - tail) * normal + tail * _log_uniform(edges, 8, 512))


def heights(recipe, cap):
    if cap not in demand.STAGES or recipe not in ("M", "L"):
        raise ValueError("unknown stage law")
    edges = np.arange(1, cap) + 0.5
    if cap != 4096:
        return _masses(_log_uniform(edges, 400, cap))
    share, short, long = {"M": (0.55, 2048, 1024), "L": (0.80, 1024, 512)}[recipe]
    return _masses(
        share * _log_uniform(edges, 64, short) + (1 - share) * _log_uniform(edges, long, 4096)
    )
