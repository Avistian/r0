"""Refuse leaked, duplicated and substituted delivered tasks."""

import unittest

import pytest
from history_interactions import delivered


class Ledger(unittest.TestCase):
    def test_delivery_matches_inventory(self):
        rows = [dict(address=i, identity=str(i), accepted=i != 1) for i in range(3)]
        data = [
            dict(
                address=str(i),
                identity=str(i),
                accepted=str(int(i != 1)),
                delivered=str(int(i == 0)),
            )
            for i in range(3)
        ]
        assert delivered(rows, data) == [rows[0]]
        for field, value in (
            ("address", "0"),
            ("identity", "other"),
            ("delivered", "1"),
            ("accepted", "1"),
        ):
            with pytest.raises(ValueError, match="delivery"):
                delivered(rows, [data[0], dict(data[1], **{field: value}), data[2]])
