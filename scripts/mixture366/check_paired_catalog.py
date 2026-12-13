"""Catalog overlaps stay explicit and support totals are reconciled per group."""

import unittest
from collections import Counter

import pytest
from paired_catalog import reconcile


class Catalog(unittest.TestCase):
    def test_group_level_reconciliation_preserves_duplicate_membership(self):
        key = (2, (4, 1))
        targets = {("CC18", "classification", "1"): key, ("OpenML", "classification", "1"): key}
        expected = {"CC18_classification": 0.7, "OpenML_classification": 0.7}
        result = reconcile(targets, Counter({key: 70}), "classification", expected)
        assert list(result.values()) == [70, 70]
        with pytest.raises(ValueError, match="catalog"):
            reconcile(
                targets,
                Counter({key: 70}),
                "classification",
                dict(expected, CC18_classification=0.8),
            )
