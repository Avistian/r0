"""Check the frozen selection rule at the quality and share boundaries."""

import unittest
from copy import deepcopy

import pytest
from balance_decision import evaluate, winner


class Balance(unittest.TestCase):
    def setUp(self):
        self.stats = [
            dict(scored=2400, clf=1600, delivered=1008, clf_pass=1440, weak=48) for _ in range(2)
        ]
        self.reports = [
            dict(
                after={
                    t: dict(coverage=c) for t, c in [("classification", 0.85), ("regression", 0.8)]
                },
                sensitivity={
                    t: dict(q10=c, behavior=0.7)
                    for t, c in [("classification", 0.85), ("regression", 0.8)]
                },
            )
            for _ in range(4)
        ]
        self.shares = [[504, 100, 404], [505, 99, 404]]

    def test_one_failed_gate_disqualifies(self):
        def run():
            return evaluate(self.stats, self.reports, self.shares)["eligible"]

        assert run()
        for mapping, key, value in [
            (self.stats[0], "weak", 49),
            (self.stats[1], "clf_pass", 1439),
            (self.reports[2]["sensitivity"]["classification"], "q10", 0.849),
            (self.reports[3]["after"]["regression"], "coverage", 0.799),
            (self.shares, 0, [503, 100, 405]),
            (self.shares, 1, [505, 100, 403]),
        ]:
            old = mapping[key]
            mapping[key] = value
            assert not run()
            mapping[key] = old

    def test_weakest_probe_breaks_a_margin_tie_and_width_is_separate(self):
        a = evaluate(self.stats, self.reports, self.shares)
        b = deepcopy(a)
        b["min_behavior"] -= 0.01
        result = {"regular-behavior": b, "regular-margin": a, "width-native": a}
        assert winner(result, "regular") == "regular-margin"
        b["margin"] += 0.001
        assert winner(result, "regular") == "regular-behavior"
        b["eligible"] = False
        a["eligible"] = False
        assert winner(result, "regular") == "HOLD"

    def test_incomplete_pairs_refused(self):
        with pytest.raises(ValueError, match="incomplete confirmation"):
            evaluate(self.stats, self.reports[:3], self.shares)
