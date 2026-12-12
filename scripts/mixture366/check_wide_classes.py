"""Class targets are assigned before the probe, independently of pass or fail."""

import unittest

import numpy as np
import pytest
from robust_draws import curved
from wide_classes import schedule


class Classes(unittest.TestCase):
    def test_strata(self):
        rows = [
            dict(address=i, task="classification", active=w)
            for i, w in enumerate([96, 192, 384] * 22)
        ]
        plan = schedule(rows)
        assert [plan[i] for i in range(0, 54, 3)] == [2] * 10 + [3] * 8
        assert 54 not in plan
        assert plan == schedule(list(reversed(rows)))

    def test_width_class_law(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(1024, 96))
        y = rng.integers(10, size=1024)
        for k in (2, 3):
            a = curved(x, y, 7, "partition", classes=k)
            assert len(set(a)) == k
            x[614:] *= -1
            assert np.array_equal(a[:614], curved(x, y, 7, "partition", classes=k)[:614])
        with pytest.raises(ValueError, match="classes"):
            curved(x, y, 7, "partition", classes=1)
