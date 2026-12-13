"""Future rows cannot influence assigned shapes, value transforms or masks."""

import unittest

import numpy as np
from shape_joint import shaped


class Shapes(unittest.TestCase):
    def test_context_isolated_from_future(self):
        x = np.random.default_rng(16).normal(size=(1024, 16))
        for mode in ("narrow", "masked", "tail"):
            a = shaped(x, 650400, mode)
            changed = x.copy()
            changed[614:] *= 30
            b = shaped(changed, 650400, mode)
            np.testing.assert_equal(a[:614], b[:614])
            if mode == "narrow":
                assert 2 <= a.shape[1] <= 4
            if mode == "masked":
                assert np.isnan(a[:614]).any()
            if mode == "tail":
                assert np.isfinite(a).all()
