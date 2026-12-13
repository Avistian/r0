"""Regression choice must preserve the weak-table and coverage gates on every panel."""

import unittest
from copy import deepcopy

import pytest
from allocation_decision import compare, gates
from width_audit import extend


class Decision(unittest.TestCase):
    def test_quality_boundaries(self):
        counts = dict(scored=2400, clf=1600, delivered=1008, clf_pass=1440, weak=48)
        limits = dict(classification=0.85, regression=0.8)
        report = dict(
            after={k: dict(coverage=v) for k, v in limits.items()},
            sensitivity={k: dict(q10=v, behavior=0.7) for k, v in limits.items()},
        )
        assert gates([counts] * 2, [report] * 4)["pass"]
        bad = deepcopy(report)
        bad["sensitivity"]["classification"]["q10"] = 0.849999
        assert not gates([counts] * 2, [report] * 3 + [bad])["pass"]
        assert not gates([counts, dict(counts, weak=49)], [report] * 4)["pass"]

    def test_every_inventory_must_have_fewer_pairs(self):
        result = {"pass": True, "regression": {"behavior": 0.75}}
        results = {k: deepcopy(result) for k in ("breadth", "a", "b")}
        item = dict(pairs=100, hard=3, useful=216)
        stats = [
            dict(breadth=item, a=dict(item, pairs=10), b=dict(item, pairs=80)),
            dict(breadth=item, a=item, b=dict(item, pairs=79)),
        ]
        assert compare(stats, results) == "b"
        results["b"]["pass"] = False
        assert compare(stats, results) == "breadth"

    def test_width_budget_cannot_be_filled_from_unrelated_rows(self):
        with pytest.raises(ValueError, match="insufficient accepted pool"):
            extend([dict(accepted=False)] * 2400, [dict(width=4, accepted=False)] * 120, 36906)
