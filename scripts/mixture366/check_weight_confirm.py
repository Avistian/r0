"""Reconstruct selected classifier addresses while preserving the regression cohort."""

import unittest

from weight_confirm import assemble


class Assemble(unittest.TestCase):
    def test_address_order_and_missing_shape(self):
        key = (6, 9, 12, 12)
        pool = [dict(task="classification", address=i) for i in [3, 1, 7]]
        choices = {key: [pool[0], dict(task="regression", address=2)]}
        by_policy = {"5": [[1, 2]]}
        rows = assemble(pool, choices, by_policy, (*key, 5))["primary"]
        assert [r["address"] for r in rows] == [1, 2, 7]
        assert assemble(pool, choices, by_policy, (12, 9, 12, 12, 5)) == {}
