"""Controls with known additive and interacting targets."""

import unittest

import numpy as np
from interactions import kernels, probe


class Interactions(unittest.TestCase):
    def test_non_linear_main_effect_vs_xor(self):
        x = np.tile(np.array([[a, b] for a in range(4) for b in range(4)]), (32, 1))
        a, b = x.T
        y = (a - 1.5) ** 2 + 2 * (b == 1)
        assert abs(probe(x, y, 384, False)["gain"]) < 0.001
        xor = ((a % 2) != (b % 2)).astype(int)
        for clf in (True, False):
            assert probe(x, xor, 384, clf)["gain"] > 0.98

    def test_explicit_tensor_for_two_columns(self):
        x = np.array([[0, 1], [1, 1], [0, 0], [1, 0], [0, 1]])
        a, p = kernels(x, 4)
        z = 2 * x - 1
        t = z.prod(axis=1)
        np.testing.assert_allclose(a, z @ z[:4].T / 2)
        np.testing.assert_allclose(p, np.outer(t, t[:4]))

    def test_unseen_values_do_not_change_context(self):
        x = np.arange(128, dtype=float).reshape(64, 2)
        a = kernels(x, 48)
        x[-1] = np.nan
        b = kernels(x, 48)
        for u, v in zip(a, b, strict=True):
            np.testing.assert_allclose(u[:-1], v[:-1])

    def test_signed_gains_and_constant_query(self):
        from interaction_report import summarize

        rows = [dict(additive=0.0, pairwise=g, gain=g) for g in [-0.5, -0.01, 0.3, 0.4]]
        x = np.arange(48).reshape(-1, 2)
        rows.append(probe(x, np.ones(len(x)), 16, False))
        result = summarize(rows)
        assert result["n"] == 5
        assert result["scored"] == 4
        assert result["positive"] == 0.5
        assert result["negative"] == 0.25
