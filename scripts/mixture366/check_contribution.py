"""An extra hit from the same family cannot raise its share of a shared point."""

import unittest

from balance_contribution import credit


class Contribution(unittest.TestCase):
    def test_duplicates_overlap_and_misses(self):
        count, scores = credit([[0, 1, 2], [0, 1], [], [2, 3]], ["a", "a", "b", "c"])
        assert count == 3
        assert list(scores["a"]) == [2, 1, 1.5]
        assert list(scores["b"]) == [2, 0, 1]
        assert list(scores["c"]) == [1, 0, 0.5]
