"""A fixed single inventory cannot draw substitutes from the pooled bank."""

import unittest

import numpy as np
import pytest
from single import addresses, tail_weights


class Single(unittest.TestCase):
    def test_schedule(self):
        for j in range(48):
            ids = addresses(j)
            assert len(ids) == len(set(ids)) == 72
            assert sum(i % 3 == 0 for i in ids) == 24
            assert min(ids) >= 201600 + j * 7200 + 2400 + 1080

    def test_extremes(self):
        x = np.zeros((100, 8))
        x[:, 5] = np.arange(100)
        x[:, 6] = np.arange(100)[::-1]
        weights = tail_weights([x])
        assert weights[:10].tolist() == [3.0] * 10
        assert weights[-10:].tolist() == [3.0] * 10
        assert weights[10:-10].tolist() == [1.0] * 80
        with pytest.raises(ValueError, match="reference"):
            tail_weights([np.full_like(x, np.nan)])
