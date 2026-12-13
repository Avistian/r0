"""Cross-check weighted ranking, task quotas and tie handling on synthetic descriptors."""

import unittest
from collections import Counter

import numpy as np
from core_share import role
from numeric_screen import indices, keys
from numeric_validation import choose
from report import KEYS


class Numeric(unittest.TestCase):
    def test_grid_size_and_overlap(self):
        broad, fine = keys()
        assert len(broad) == 1080
        assert len(fine) == 1125
        assert len(set(broad) & set(fine)) == 3

    def test_independent_selection(self):
        rng = np.random.default_rng(42)
        rows = []
        for i in range(940):
            f = dict(zip(KEYS, rng.random(8), strict=True))
            f.update(width=int(rng.choice([8, 16, 17, 32, 33, 64])), categorical=i % 4 == 0)
            rows.append(
                dict(
                    address=i,
                    task="classification",
                    family="graph-augmented" if i < 540 else "additive",
                    operation="native" if i < 340 else "curved",
                    accepted=True,
                    features=f,
                )
            )
        plan = {"classification": [12, 0, 280, 96]}
        expected = indices(rows, [(12, 1.25, 1.1, 0.95, "margin")], {"margin": plan})[0]
        selected = choose(rows, plan, [1.25, 1.1, 0.95])
        assert [r["address"] for r in selected] == list(expected)
        assert Counter(map(role, selected)) == {0: 280, 1: 96, 2: 296}
