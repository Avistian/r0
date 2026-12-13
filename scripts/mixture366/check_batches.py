"""The inventory-wide optimum can change which examples share an update."""

import unittest

from balance_batches import groups


class Batches(unittest.TestCase):
    def test_stragglers_stay_in_their_update(self):
        keys = list("ababababa")
        assert groups(keys, 2, 2) == [1] * 9
        assert groups(keys, 2, 4) == [2, 2, 2, 2, 1]
        assert sorted(groups(keys, 3, 9)) == [1, 2, 3, 3]
