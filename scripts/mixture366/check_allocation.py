"""Oracles for exact family allocations and matched support."""

import unittest
from collections import Counter

import numpy as np
from allocation import FAMILIES, allocations, choose, measure
from scipy.spatial.distance import cdist


class Allocation(unittest.TestCase):
    def test_stratified_selector(self):
        quota = allocations()
        assert len(set(map(tuple, quota))) == 128
        assert all(sum(q) == 336 and min(q) > 0 and 168 <= q[0] <= 201 for q in quota)
        names = [f for f in FAMILIES for _ in range(220)]
        order = np.random.default_rng(42).permutation(len(names))
        result = choose(names, order, quota)
        for q, ids in zip(quota, result, strict=True):
            remaining = Counter(dict(zip(FAMILIES, q, strict=True)))
            expected = []
            for i in order:
                if remaining[names[i]] > 0:
                    expected.append(i)
                    remaining[names[i]] -= 1
            assert list(ids) == sorted(expected)

    def test_distance_support(self):
        rng = np.random.default_rng(52)
        x, y = rng.random((30, 4)), rng.random((100, 4))
        ids = np.stack([rng.permutation(100)[:40] for _ in range(12)])
        actual = measure(x, y, ids, 24, [0.01] * 4)
        for j in range(20):
            a = x[np.random.default_rng(366 + j).permutation(len(x))[:24]]
            scale = np.maximum(a.std(0), 0.01)
            r = np.sort(cdist(a / scale, a / scale))[:, 3]
            for i, row in enumerate(ids):
                b = y[row[np.random.default_rng(366 + j).permutation(40)[:24]]]
                assert actual[i, j] == np.mean(cdist(a / scale, b / scale).min(axis=1) <= r)


if __name__ == "__main__":
    unittest.main()
