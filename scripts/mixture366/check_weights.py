"""Independent checks for withheld slots, double weights and metadata boundaries."""

import unittest
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from open_profiles import cell
from replicate import requested
from response import FAMILIES, response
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

    def test_seed_controls_address_subset(self):
        plan = {"pick": [("tree/soft-pruned", "argmax", 2), ("graph/tree", "argmax", 1)]}
        for seed in (36660, 36670, 36680):
            catalog = TrainingMixture("control", seed=seed, rows=256, context=192)
            ids = requested(plan, seed)
            counts = Counter((catalog.proposal(i).family, i % 12) for i in ids)
            assert counts == {(f, j): w for f, _, w in plan["pick"] for j in range(12)}
        assert requested(plan, 36660) != requested(plan, 36670)

    def test_short_context_ignores_queries_when_fitting(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(256, 8))
        y = rng.integers(0, 3, size=256)
        changed = x.copy()
        changed[192:] = 100
        for family in FAMILIES:
            a, b = response(x, y, 4, family, 0, 192)
            u, v = response(changed, y, 4, family, 0, 192)
            np.testing.assert_equal(a[:192], u[:192])
            np.testing.assert_equal(b[:192], v[:192])

    def test_open_cells(self):
        assert cell(4, 0) == (0, 0)
        assert cell(64, 0.05) == (4, 2)
        assert cell(65, 0.3) == (5, 4)


if __name__ == "__main__":
    unittest.main()
