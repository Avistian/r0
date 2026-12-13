"""Check that reserved addresses have no influence on fit selection."""

import unittest

import pytest
from report import KEYS, TASKS
from transfer_split import RESERVED, split


class Transfer(unittest.TestCase):
    def test_inventory_replaces_old_flags_before_fit(self):
        plan = {t: [2, 12] for t in TASKS}
        rows = [
            dict(family=f, task=t, width=w, address=i, accepted=True, delivered=True)
            for i, (f, t, w) in enumerate(RESERVED)
        ]
        for i in range(4, 44):
            rows.append(
                dict(
                    family="additive",
                    task=TASKS[i % 2],
                    width=16,
                    address=i,
                    accepted=True,
                    delivered=False,
                    features=dict.fromkeys(KEYS, float(i)),
                )
            )
        fit, held = split(rows, plan)
        assert len(fit) == 12
        assert all(r["delivered"] for r in fit)
        assert len(held) == 4
        assert not any(r["delivered"] for r in held)
        assert {r["address"] for r in fit}.isdisjoint(r["address"] for r in held)
        for r in rows[:4]:
            r["accepted"] = False
        assert split(list(reversed(rows)), plan)[0] == fit
        with pytest.raises(ValueError, match="missing reserved"):
            split(rows[1:], plan)
