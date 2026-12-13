"""Check the closed forms against exhaustive subsets, including ties."""

import unittest
from itertools import combinations
from statistics import mean

from numeric_budget import expected, miss


class Budget(unittest.TestCase):
    def test_equal_subsets(self):
        scores = [4, 3, 3, 0, -1, -2]
        for m in range(1, len(scores) + 1):
            values = [max(part) for part in combinations(scores, m)]
            assert abs(expected(scores, m) - mean(values)) < 1e-12
            assert miss(len(scores), 3, m) == mean(v < 3 for v in values)
