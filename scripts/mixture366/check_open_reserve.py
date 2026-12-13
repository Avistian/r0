"""Preserve original scientific failures even for strong metadata challengers."""

import unittest

import pytest
from open_reserve import leaders


class OpenReserve(unittest.TestCase):
    def test_keep_both_budgets_and_ties_without_promoting_failed_recipes(self):
        rows = [
            dict(name=name, attempts=cost, a=a, b=b, panels=32, full="HOLD")
            for name, cost, a, b in [
                ("dense", 2400, 4, 3),
                ("other", 2400, 4, 3),
                ("route", 1200, 3, 2),
                ("weak", 1200, 1, 1),
            ]
        ]
        assert leaders(rows, ("a", "b")) == {"route", "dense", "other"}
        with pytest.raises(ValueError, match="incomplete"):
            leaders([dict(rows[0], panels=31)], ("a", "b"))

    def test_schedule_keeps_pinned_proposal_order_and_rejects_relabelled_tasks(self):
        from open_transport import align

        rows = [dict(address=i, identity=str(i), accepted=True) for i in range(3)]
        book = [
            dict(address=str(i), identity=str(i), accepted="1", delivered=str(int(i != 1)))
            for i in (2, 1, 0)
        ]
        assert [r["address"] for r in align(rows, book)] == [2, 0]
        with pytest.raises(ValueError, match="proposal"):
            align(rows, [dict(book[0], identity="other"), *book[1:]])
