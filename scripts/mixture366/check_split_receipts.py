"""Audit consumed sequences independently of a successful loader exit."""

import unittest

import pytest
from split_receipts import reconcile


class Receipts(unittest.TestCase):
    def test_equal_counts_do_not_hide_duplicate_or_reordered_consumption(self):
        rows = [dict(event="consumed", exposure=i, task_id=str(i), targets=410) for i in range(3)]
        reconcile(rows, ["0", "1", "2"])
        for bad in (rows[::-1], rows[:-1] + [rows[1]], rows[:-1] + [dict(rows[2], targets=0)]):
            with pytest.raises(ValueError, match="consumption"):
                reconcile(bad, ["0", "1", "2"])

    def test_microbatch_projection_keeps_shape_and_task_separate(self):
        from split_receipts import batches

        keys = [
            (614, 410, 8, "binary"),
            (614, 410, 8, "regression"),
            (614, 410, 9, "binary"),
            (614, 410, 8, "binary"),
        ] * 8
        report = batches(keys)
        assert report[0]["groups"] == 24
        assert report[0]["singletons"] == 16
        assert report[0]["max_group"] == 2
        assert report[-1]["groups"] == 3
        assert report[-1]["max_group"] == 16
