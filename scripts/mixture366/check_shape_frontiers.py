"""Exercise the feature-audit boundaries independently of the shape search."""

import unittest

import numpy as np
from shape_frontiers import counts, matched


class Audit(unittest.TestCase):
    def test_metadata_minimum(self):
        keys = [(5, 0)] * 5 + [(6, 0)] * 4 + [(6, 1)]
        index = np.arange(10)[None, :]
        np.testing.assert_array_equal(
            counts(keys, index, [(5, 0), (6, 0), (6, 1), (8, 1)]), [[1, 0, 0, 0]]
        )

    def test_exact_width_and_missing_bins(self):
        cols = [
            dict(features=dict(width=w, missing=m), classes=2)
            for w, m in [(96, 0), (256, 0.04), (512, 0.02), (513, 0)]
        ]
        cells, buckets = matched(cols)
        assert cells == [(5, 0), (6, 2), (7, 2), (8, 0)]
        assert buckets == [(5, 2), (6, 2), (7, 2), (8, 2)]
