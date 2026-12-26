"""An offline confidence test for contradictory support labels. Never alters training."""

import numpy as np


def adjust(probability, *, conflict):
    """Apply a bounded monotone correction after a support-only contradiction check.

    The derivative of the transformed positive probability is at least 0.5.
    The map fixes 0, 0.5 and 1 and moves each score by at most sqrt(3)/36.
    It cannot improve minority recall at a decision threshold of 0.5.
    """
    if type(conflict) is not bool:
        raise ValueError("expected a single support conflict flag")
    p = np.asarray(probability)
    if (
        p.ndim != 2
        or p.shape[1] != 2
        or len(p) == 0
        or p.dtype.kind != "f"
        or not np.isfinite(p).all()
        or not ((p >= 0).all() and (p <= 1).all())
        or not np.allclose(p.sum(1), 1.0, atol=2e-6, rtol=0)
    ):
        raise ValueError("invalid binary probability matrix")
    if not conflict:
        return p.copy()
    p = p.astype(np.float64)
    p /= p.sum(axis=1, keepdims=True)
    return p + 0.5 * p * (1 - p) * (2 * p - 1)
