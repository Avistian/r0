"""A failed delivery cannot win a matched comparison by omission."""

import unittest

from matched_widths import frontier


class Frontier(unittest.TestCase):
    def test_pareto_members_keep_ties_and_tradeoffs(self):
        rows = [
            dict(name=k, panels=n, x=a, y=b)
            for k, n, a, b in (
                ("best", 32, 2, 2),
                ("same", 32, 2, 2),
                ("trade", 32, 3, 1),
                ("below", 32, 1, 1),
                ("missing", 30, 4, 4),
            )
        ]
        assert frontier(rows, ("x", "y")) == {"best", "same", "trade"}
