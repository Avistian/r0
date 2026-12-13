"""Reconstruct the search ledger before measuring breadth."""

import unittest

import pytest
from paired_breadth import decisions


class Breadth(unittest.TestCase):
    def test_do_not_silently_drop_or_accept_a_proposal(self):
        rows = [dict(address=i, identity=str(i), accepted=i != 1) for i in range(3)]
        book = [
            dict(
                address=str(i),
                identity=str(i),
                accepted=str(int(i != 1)),
                delivered=str(int(i == 0)),
            )
            for i in range(3)
        ]
        output = decisions(rows, book[::-1])
        assert [r["delivered"] for r in output] == [True, False, False]
        for changed in (
            book[:-1],
            book + [book[0]],
            [book[0], book[0], book[2]],
            [book[0], dict(book[1], identity="bad"), book[2]],
            [book[0], dict(book[1], accepted="1"), book[2]],
            [book[0], dict(book[1], delivered="1"), book[2]],
        ):
            with pytest.raises(ValueError, match="proposal"):
                decisions(rows, changed)

    def test_detect_misattributed_mass_even_when_grand_total_matches(self):
        from paired_breadth import reconcile

        rows = [
            dict(family=f, task="regression", accepted=True, delivered=i)
            for i, f in enumerate(["periodic", "partition"])
        ]
        total = dict(attempts=2, accepted=2, delivered=1)
        groups = [dict(r, attempts=1) for r in rows]
        reconcile(rows, total, groups)
        with pytest.raises(ValueError, match="totals"):
            reconcile(rows, total, [dict(r, delivered=1 - r["delivered"]) for r in groups])
