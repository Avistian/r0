"""Small public-schedule witnesses for exact family substitutions and failures."""

import json
import unittest
from collections import Counter
from pathlib import Path

import pytest
from catalog import validate
from compare_catalog import CORE, replace
from portfolio import SIZES
from screen import schedule

from r0.modules.generation import TrainingMixture


class PortfolioTests(unittest.TestCase):
    def test_cells_and_refusal_do_not_change_allocation(self):
        plan = TrainingMixture("control", seed=36640)
        draws = []
        for i in range(576):
            p = plan.proposal(i)
            draws.append(
                dict(
                    family=p.family,
                    width=p.width,
                    task=bool(p.classes),
                    seed=36640,
                    address=i,
                    accepted=i != 0,
                )
            )
        validate(draws, 36640)
        with pytest.raises(ValueError, match="incomplete"):
            validate(draws[:-1] + draws[:1], 36640)
        recipe = (
            Path(__file__).resolve().parents[2]
            / "docs/verification/issue366/search/current/best.json"
        )
        base = [
            dict(family=f, width=(8, 16, 32, 64)[i % 4], task=bool(i % 3), address=i)
            for i, f, _ in sorted(schedule(recipe, 7200))
        ]
        ranking = sorted(plan.weights)
        settings = dict(ranked=ranking, slot_seed=36641)
        for size in SIZES:
            result = replace(base, draws, settings, size)
            counts = Counter(r["family"] for r in result)
            assert counts[CORE] == 624
            assert len(result) == 1200
            for name in ranking:
                assert counts[name] == (12 if name in ranking[:size] else 0)
        assert draws[0] in result
        assert sum(not r.get("accepted", True) for r in result) == 1
        assert all(r["address"] >= 13200 for r in base)
        assert json.loads(recipe.read_bytes())["weights"][0][2] == 52


if __name__ == "__main__":
    unittest.main()
