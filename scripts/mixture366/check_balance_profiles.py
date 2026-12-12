"""Refine the open-ended width bucket without changing the historical score."""

import unittest

from balance_profiles import hits


class Profiles(unittest.TestCase):
    def test_partial_width_match(self):
        rows = [dict(features=dict(width=w, missing=0), classes=0) for w in [96] * 5 + [192] * 4]
        score = hits(rows, len(rows))
        assert score[1, (5, 0)] == 100
        assert score[3, (5, 0)] == 100
        assert score[3, (6, 0)] == 0
        assert score[3, (8, 0)] == 0
        assert score[2, (5, 0)] == 100
        assert score[2, (6, 0)] == 0
