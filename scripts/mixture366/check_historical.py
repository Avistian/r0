"""Check incremental coverage gains against a direct residual calculation."""

import unittest

import numpy as np
import pytest
from historical import distances, greedy


class Historical(unittest.TestCase):
    def test_exact_residual_and_quota(self):
        rng = np.random.default_rng(42)
        k = rng.random((35, 16))
        k[k < 0.5] = 0
        roles = np.arange(len(k)) % 3
        limits = np.array([5, 2, 3])
        actual = greedy(k, roles, limits, 0.85)
        left = limits.copy()
        expected = []
        for _ in range(sum(limits)):
            weight = np.prod(1 - 0.85 * k[expected], axis=0)
            gain = k @ weight
            gain[expected] = -np.inf
            gain[left[roles] == 0] = -np.inf
            i = int(gain.argmax())
            left[roles[i]] -= 1
            expected.append(i)
        assert np.array_equal(actual, np.sort(expected))
        assert limits.tolist() == [5, 2, 3]
        with pytest.raises(ValueError, match="quota"):
            greedy(k, roles, [22, 2, 3], 0.85)

    def test_constant_columns_and_overlap(self):
        a = np.ones((5, 8))
        b = np.ones((3, 8))
        d = distances(b, [a, a])
        assert d.shape == (3, 10)
        assert np.all(d == 0)
        with pytest.raises(ValueError, match="insufficient"):
            distances(b, [a[:3]])

    def test_tail_weight_is_applied_once_per_reference(self):
        k = np.array([[0.9, 0.0], [0.0, 0.6], [0.0, 0.5]])
        group = np.zeros(3, dtype=int)
        assert greedy(k, group, [1, 0, 0], 0.85).tolist() == [0]
        assert greedy(k, group, [1, 0, 0], 0.85, weights=np.array([1.0, 2.0])).tolist() == [1]
        assert greedy(k, group, [2, 0, 0], 0.85, weights=np.array([1.0, 2.0])).tolist() == [0, 1]
        with pytest.raises(ValueError, match="weights"):
            greedy(k, group, [2, 0, 0], 0.85, weights=np.array([1.0, -1.0]))
