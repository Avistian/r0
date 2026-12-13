"""Protect strict difficulty thresholds and matched source identities."""

import unittest

import pytest
from paired_regression import tally


class Audit(unittest.TestCase):
    def test_count_rewrites_separately_from_filter_losses(self):
        rows = [
            dict(address=i, native=x, score=y, accepted=a, delivered=d)
            for i, (x, y, a, d) in enumerate(
                [(0, 0.15, 1, 1), (0.2, 0.1, 0, 0), (0.1, 0.14, 1, 0), (0.1, 0.13, 1, 1)]
            )
        ]
        result = tally(rows)
        assert [
            result[k]
            for k in ("native_hard", "lost", "added", "hard", "accepted_hard", "delivered_hard")
        ] == [3, 1, 1, 3, 2, 1]
        for bad in [
            rows[0],
            dict(rows[0], address=9, accepted=0),
            dict(rows[0], address=9, score=float("nan")),
        ]:
            with pytest.raises(ValueError, match="regression"):
                tally(rows + [bad])
