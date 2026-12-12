"""Reserving supplements cannot change the denominator or bypass role counts."""

import unittest

import numpy as np
from routed_grid import fill, quotas


class RoutedGrid(unittest.TestCase):
    def test_fill_preserves_priority_and_fails_short(self):
        parts = [np.array([3, 5, 0]), np.array([1, 4]), np.array([2])]
        groups = np.array([0, 1, 2, 0, 1, 0])
        assert fill(parts, groups, [0], (2, 1, 1)).tolist() == [0, 1, 2, 3]
        assert fill(parts, groups, [0, 3, 5], (2, 1, 1)) is None
        assert fill(parts, groups, [], (2, 1, 2)) is None

    def test_coupled_quotas(self):
        for native in range(272, 313, 8):
            c, r = quotas(native)
            assert sum(c) == 672
            assert sum(r) == 336
            assert (np.array(c) + r).tolist() == [504, 96, 408]
