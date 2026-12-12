"""One fixed nominal-width schedule. Selection precedes all filtering."""

import unittest
from collections import Counter

from stratified import draw_ids


class Stratified(unittest.TestCase):
    def test_equal_bands(self):
        seen = set()
        for j in range(48):
            ids = draw_ids(j)
            assert ids == sorted(set(ids))
            assert not seen.intersection(ids)
            seen.update(ids)
            assert Counter(i % 4 for i in ids if i % 3) == dict.fromkeys(range(4), 198)
            assert Counter(i % 4 for i in ids if not i % 3) == dict.fromkeys(range(4), 90)
            assert all((i - 201600 - 7200 * j) % 3600 >= 2400 for i in ids)
