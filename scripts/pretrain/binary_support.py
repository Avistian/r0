"""An offline stress test for errors in the labeled context of a binary table."""

import numpy as np


def flip(support, *, seed, fraction):
    """Change a seeded subset of context labels while keeping both classes visible.

    Keep one randomly chosen example of each class. Draw the rest without
    replacement, independently of class names. A positive dose changes at least
    one label. There is deliberately no access to query examples or labels.
    """
    y = np.asarray(support)
    if y.ndim != 1 or y.dtype.kind not in "iu" or not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError("expected both binary classes in the context")
    if type(seed) is not int or seed < 0:
        raise ValueError("invalid noise seed")
    if type(fraction) not in (int, float) or not 0 <= fraction <= 0.1:
        raise ValueError("invalid noise fraction")
    out = y.copy()
    if not fraction:
        return out
    count = max(1, round(len(y) * fraction))
    if count > len(y) - 2:
        raise ValueError("cannot keep a witness for both classes")
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(y))
    _, witnesses = np.unique(y[order], return_index=True)
    selected = np.delete(order, witnesses)[:count]
    out[selected] = 1 - y[selected]
    return out
