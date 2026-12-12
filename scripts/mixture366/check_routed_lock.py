"""Both tasks must use a common set of reservations and pass on the same panels."""

import unittest

import numpy as np
import pytest
from routed_lock import pick


class RoutedLock(unittest.TestCase):
    def test_matched_failures(self):
        shape = (6, 3, 6, 6, 280)
        a, b, c = [(*shape, k) for k in (0, 1, 2)]
        r = (*shape, 4)
        matrix = np.array([[0.9, 0.9, 0.82], [0.8, 0.89, 0.83], [0.9, 0.84, 0.83]])
        result = pick(
            [{a: x, b: y, (*shape[:4], 288, 5): 1.0} for x, y, _ in matrix],
            [{r: z, c: 0.7} for z in matrix[:, 2]],
        )
        assert result["primary"] == (*shape, 1, 4)
        assert not result["all_pass"]
        assert result["passing"] == 2

    def test_disjoint_failures(self):
        shape = (6, 3, 6, 6, 280)
        a, b, r = [(*shape, k) for k in (0, 1, 4)]
        clf = [{a: 0.84, b: 0.9}, {a: 0.9, b: 0.84}]
        reg = [{r: 0.79}, {r: 0.85}]
        result = pick(clf, reg)
        assert result["primary"] == (*shape, 0, 4)
        assert result["passing"] == 1
        with pytest.raises(ValueError, match="unmatched"):
            pick(clf, reg[:1])
