"""Assignment is determined by context and address, including ties."""

import unittest
from collections import Counter

import numpy as np
import pytest
from routed_draw import assign, quality


class Routing(unittest.TestCase):
    def test_independent_of_query(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(1024, 8))
        y = x[:, 0].copy()
        for i in [3, 4]:
            z = y if i == 3 else (y > 0).astype(int)
            a = quality(x, z, i)
            xx, zz = x.copy(), z.copy()
            xx[614:] = 1e6
            zz[614:] = 0
            assert a == quality(xx, zz, i)
            assert a > 0.8

    def test_quota_ties_and_identity(self):
        scores = {i: 0.0 for i in range(1080)}
        first = assign(scores, 32)
        assert first == assign(dict(reversed(scores.items())), 32)
        assert first[0] == first[1] == ("graph-augmented", "native")
        assert Counter(op for _, op in first.values()) == {"native": 573, "curved": 507}
        assert sum(f == "graph-augmented" for f, _ in first.values()) == 688
        with pytest.raises(ValueError, match="inventory"):
            assign({1: 0.0}, 32)
        with pytest.raises(ValueError, match="inventory"):
            assign({**scores, 1: float("nan")}, 32)
