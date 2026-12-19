"""Integrate compute over the variable-size generator's distribution."""

from functools import lru_cache

import numpy as np
from graph_supply import demand
from graph_supply.size_law import heights as heights
from graph_supply.size_law import widths as widths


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
