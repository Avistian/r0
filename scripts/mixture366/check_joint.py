"""Cross-check quota conservation and frontier selection with independent examples."""

import unittest
from itertools import product

import numpy as np
from joint_grid import quotas, settings
from joint_open import flags


class Grid(unittest.TestCase):
    def test_inventory(self):
        rows = quotas()
        assert rows.shape == (1024, 7)
        assert np.all(rows[:, 0] == 224)
        assert np.all(rows.sum(1) == 336)
        assert np.all(rows > 0)
        assert len(set(map(tuple, rows))) == 1024
        keys = settings()
        assert keys.shape == (8193, 8)
        assert np.all(keys > 0)
        assert keys[0].tolist() == [12, 1.15, 1.2, 0.95, 1, 1, 1, 1]

    def test_factorized_frontier(self):
        c = np.array([[1, 2], [2, 1], [1, 1], [1, 2]])
        r = np.array([[1, 0], [1, 1], [2, 0]])
        left = np.array([True, False, True, True])
        right = np.array([True, False, True])
        actual = [
            (i, j)
            for i, j in product(np.flatnonzero(flags(c, left)), np.flatnonzero(flags(r, right)))
        ]
        pairs = list(product(np.flatnonzero(left), np.flatnonzero(right)))

        def value(p):
            return np.r_[c[p[0]], r[p[1]]]

        assert actual == [
            p
            for p in pairs
            if not any(np.all(value(q) >= value(p)) and np.any(value(q) > value(p)) for q in pairs)
        ]
        assert not flags(c, np.zeros(len(c), bool)).any()
