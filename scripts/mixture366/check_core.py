"""Reconcile core reservations against an independently filled delivery."""

import unittest
from collections import Counter

import numpy as np
from core_audit import fill
from core_share import plans, role
from report import KEYS


class Core(unittest.TestCase):
    def test_graph_family_is_not_synonymous_with_native_response(self):
        rows = [
            dict(family=f, operation=op)
            for f, op in [
                ("graph-augmented", "native"),
                ("graph-augmented", "curved"),
                ("factor", "curved"),
            ]
        ]
        assert list(map(role, rows)) == [0, 1, 2]

    def test_reservations_consume_quota_instead_of_adding_to_it(self):
        rng = np.random.default_rng(42)
        rows = [
            dict(
                family="graph-augmented" if i % 2 else "partition",
                operation="native" if i % 2 else "masked",
                task="regression",
                address=i,
                accepted=True,
                features=dict(zip(KEYS, rng.random(8), strict=True)),
            )
            for i in range(500)
        ]
        pool, arms = plans(rows, "regression")
        for key in [(4, 0, 184, 0), (12, 1, 200, 0)]:
            selected = fill(rows, "regression", key, [])
            assert [pool[i] for i in arms[key]] == sorted(selected, key=lambda r: r["address"])
            extra = [dict(rows[0], address=501), dict(rows[1], address=502)]
            extended = fill(rows, "regression", key, extra)
            assert Counter(map(role, extended)) == {0: key[2], 2: 336 - key[2]}
            assert {501, 502} <= {r["address"] for r in extended}
