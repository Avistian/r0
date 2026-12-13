"""Fresh proposals must reproduce all decisions, including the rejected draws."""

import unittest

import pytest


class Bulk(unittest.TestCase):
    def test_compare_every_proposal(self):
        from bulk_replay import verify

        rows = [
            dict(address=i, identity=str(i), accepted=i != 1, delivered=i > 1) for i in range(1200)
        ]
        verify(rows, rows)
        for field in ("identity", "accepted", "delivered", "address"):
            changed = rows.copy()
            changed[1] = dict(
                changed[1],
                **{field: 2 if field == "address" else "other" if field == "identity" else 1},
            )
            with pytest.raises(ValueError, match="proposal"):
                verify(rows, changed)
        with pytest.raises(ValueError, match="proposal"):
            verify(rows[:-1], rows[:-1])
