"""Independent checks for withheld slots, double weights and metadata boundaries."""

import unittest
from collections import Counter
from pathlib import Path

import pytest
from open_profiles import cell
from screen import schedule
from shortlist import assemble, blocks

from r0.modules.generation import TrainingMixture


class WeightChecks(unittest.TestCase):
    def test_strata(self):
        plan = TrainingMixture("control", seed=36650)
        rows = [
            dict(
                address=i,
                seed=36650,
                family=plan.proposal(i).family,
                width=(8, 16, 32, 64)[i % 4],
                task=bool(i % 3),
                accepted=i != 0,
            )
            for i in range(1152)
        ]
        recipe = (
            Path(__file__).resolve().parents[2]
            / "docs/verification/issue366/search/catalog/incumbent.json"
        )
        base = [
            dict(address=i, family=f, width=(8, 16, 32, 64)[i % 4], task=bool(i % 3))
            for i, f, _ in sorted(schedule(recipe, 10800))
        ]
        bank = blocks(dict(source=rows, argmax=rows), 36650)
        names = [rows[0]["family"], *sorted(set(plan.weights) - {rows[0]["family"]})[:3]]
        weights = [
            (n, "source" if i % 2 else "argmax", 2 if i < 2 else 1) for i, n in enumerate(names)
        ]
        result = assemble(base, bank, weights)
        assert len({r["address"] for r in result}) == 1200
        assert sum(not r.get("accepted", True) for r in result) == 1
        assert sum(r["family"] == "graph-augmented" for r in result) == 624
        for f, m, w in weights:
            group = [r for r in result if r["family"] == f]
            assert {r["mode"] for r in group} == {m}
            assert Counter(r["address"] % 12 for r in group) == dict.fromkeys(range(12), w)
        with pytest.raises(ValueError, match="invalid portfolio"):
            assemble(base, bank, [weights[0]] * 3)

    def test_open_cells(self):
        assert cell(4, 0) == (0, 0)
        assert cell(64, 0.05) == (4, 2)
        assert cell(65, 0.3) == (5, 4)


if __name__ == "__main__":
    unittest.main()
