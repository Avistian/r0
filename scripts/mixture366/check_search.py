"""Small offline regression checks for the CPU search, independent of the native bank."""

import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from confirm import paired_effect
from leaderboard import build
from report import gates
from response import FAMILIES, SETTINGS, N, response
from screen import schedule


class SearchChecks(unittest.TestCase):
    def test_context_isolated_from_query_mutation(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(1024, 12))
        y = rng.integers(10, size=1024)
        for family in FAMILIES:
            for i in (0, 1):
                for setting in range(3):
                    a, b = response(x, y, i, family, setting)
                    changed_x, changed_y = x.copy(), y.copy()
                    changed_x[N:] *= -50
                    changed_y[N:] = 0
                    c, d = response(changed_x, changed_y, i, family, setting)
                    np.testing.assert_equal(a[:N], c[:N])
                    np.testing.assert_equal(b[:N], d[:N])
                    if family != "graph-augmented":
                        np.testing.assert_equal(b, response(x, changed_y, i, family, setting)[1])

    def test_disjoint_and_balanced(self):
        discovery = list(schedule("discovery"))
        assert Counter(i for i, _, _ in discovery) == dict.fromkeys(range(2400), 3)
        assert {i for i, _, _ in schedule("anchor")} == set(range(3600, 4800))
        assert {i for i, _, _ in schedule("baseline")} == set(range(4800, 6000))
        with tempfile.TemporaryDirectory() as folder:
            plan = Path(folder) / "plan.json"
            weights = [[f, 1, w] for f, w in zip(FAMILIES, [55, 5, 5, 10, 10, 10, 5], strict=True)]
            recipe = dict(profile="diverse", settings=SETTINGS, weights=weights)
            plan.write_text(json.dumps(recipe))
            jobs = list(schedule(plan))
            assert {i for i, _, _ in jobs} == set(range(6000, 7200))
            counts = Counter((i % 12, f) for i, f, _ in jobs)
            for family, _, weight in weights:
                for slot in range(12):
                    assert counts[slot, family] == weight
            weights[0][2] = 49
            weights[1][2] += 6
            plan.write_text(json.dumps(recipe))
            with pytest.raises(ValueError, match="invalid response weights"):
                list(schedule(plan))

    def test_ranking_retains_the_incumbent_and_refuses_mixed_panels(self):
        directory = Path(__file__).resolve().parents[2] / "docs/verification/issue366/search"
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "standings"
            build([directory / "narrow", directory / "repeat"], out)
            for name in ("best.json", "standings.json"):
                assert (out / name).read_bytes() == (directory / "current" / name).read_bytes()
            with pytest.raises(ValueError, match="mismatched comparison panel"):
                build([directory / "first", directory / "narrow"], Path(folder) / "bad")
            with pytest.raises(ValueError, match="duplicate contender"):
                build([directory / "repeat"] * 2, Path(folder) / "dup")

    def test_reject_unmatched_pairs_and_gate_boundaries(self):
        with pytest.raises(ValueError, match="unmatched upstream"):
            paired_effect([{"sha256": "a"}], [{"sha256": "b"}])
        s = dict(scored=1000, clf=100, clf_pass=90, weak=3)
        p = dict(classification=dict(coverage=0.85), regression=dict(coverage=0.8))
        assert set(gates(s, p).values()) == {"PASS"}
        for change in (dict(scored=999), dict(clf_pass=89), dict(weak=4)):
            assert list(gates(s | change, p).values()).count("HOLD") == 1


if __name__ == "__main__":
    unittest.main()
