"""Both proposal and delivery task counts are explicit for the exposure experiment."""

import unittest

import numpy as np
from exposure import addresses, quota


class Exposure(unittest.TestCase):
    def test_schedule(self):
        for j in range(48):
            ids = addresses(j)
            assert len(ids) == len(set(ids)) == 72
            assert all(i % 3 and i % 4 in (1, 2) for i in ids)
            assert min(ids) >= 201600 + 7200 * j + 6000
            assert max(ids) < 201600 + 7200 * (j + 1)

    def test_coupled_delivery(self):
        for n in (264, 268, 272):
            c, r = quota(n)
            assert sum(c) == 654
            assert sum(r) == 354
            assert (np.array(c) + r).tolist() == [504, 96, 408]

    def test_denominator(self):
        import pytest
        from allocation_decision import gates

        counts = [dict(scored=1200, clf=824, delivered=1008, clf_pass=742, weak=24)]
        tasks = ("classification", "regression")
        reports = [
            dict(
                after={k: dict(coverage=0.9) for k in tasks},
                sensitivity={k: dict(q10=0.9, behavior=0.75) for k in tasks},
            )
        ]
        with pytest.raises(ValueError, match="population"):
            gates(counts, reports, budget=1200)
        assert gates(counts, reports, budget=1200, shifted=True)["pass"]
        counts[0]["weak"] = 25
        assert not gates(counts, reports, budget=1200, shifted=True)["pass"]
