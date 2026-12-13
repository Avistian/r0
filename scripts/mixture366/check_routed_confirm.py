"""Refuse denominator drift on both the single and pooled budgets."""

import unittest

import pytest
from allocation_decision import gates


class Volume(unittest.TestCase):
    def test_strict_budget(self):
        counts = [dict(scored=1200, clf=800, delivered=1008, clf_pass=720, weak=24)]
        tasks = ("classification", "regression")
        reports = [
            dict(
                after={k: dict(coverage=0.9) for k in tasks},
                sensitivity={k: dict(q10=0.9, behavior=0.75) for k in tasks},
            )
        ]
        with pytest.raises(ValueError, match="population"):
            gates(counts, reports)
        assert gates(counts, reports, budget=1200)["pass"]
        counts[0]["weak"] = 25
        assert not gates(counts, reports, budget=1200)["pass"]
        with pytest.raises(ValueError, match="budget"):
            gates(counts, reports, budget=1300)
