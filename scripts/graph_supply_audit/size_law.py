"""Exact integer shape probabilities from the two proposed variable-size curricula."""

import math
from functools import lru_cache

import numpy as np
from graph_supply import demand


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


@lru_cache(maxsize=256)
def _coefficients(a, b, cls):
    # The transformer's matmuls have degree at most two in the number of
    # columns. Evaluate the polynomial once per height, without rounding widths.
    terms = []
    for n in range(a, b + 1):
        u, v, w = (
            demand.forward_flops(n, f, demand.context_size(n), cls, pooled=True) for f in (1, 2, 3)
        )
        quadratic = (w - 2 * v + u) // 2
        linear = v - u - 3 * quadratic
        terms.append((u - quadratic - linear, linear, quadratic))
    return np.array(terms, dtype=np.float64)


def work(rows, masses, features, probabilities, classification):
    a, b = int(rows.min()), int(rows.max())
    coeff = _coefficients(a, b, classification)[rows - a]
    moments = [np.sum(probabilities), probabilities @ features, probabilities @ (features**2)]
    return float((masses @ coeff) @ moments)
