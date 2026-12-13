"""Adversarial checks for confirmation integrity."""

import unittest

import pytest
from joint_validation import disjoint, freeze, partition


class Validation(unittest.TestCase):
    def test_partition(self):
        starts = []
        for i in range(48):
            phase, offsets = partition(i)
            assert phase == ("development" if i < 12 else "reserved")
            starts.extend(o + 3600 for o in offsets.values())
        assert sorted(starts) == list(range(201600, 547200, 3600))
        for i in (-1, 48):
            with pytest.raises(ValueError, match="invalid block"):
                partition(i)

    def test_cross_inventory_repeat(self):
        hashes = set()
        disjoint(hashes, ["a" * 64, "b" * 64], 2)
        for group in [["c" * 64, "a" * 64], ["d" * 64, "d" * 64], ["c" * 64]]:
            with pytest.raises(ValueError, match="source hashes"):
                disjoint(hashes, group, 2)
            assert len(hashes) == 2

    def test_reject_confirmation_in_selection(self):
        with pytest.raises(ValueError, match="development series"):
            freeze([{}] * 13, {})


class Comparison(unittest.TestCase):
    def test_match_block_before_computing_gain(self):
        from joint_progress import paired

        base = {0: 0.1, 1: 0.5, 2: 0.3}
        candidate = {1: 0.7, 0: 0.2, 2: 0.3}
        changes = paired(base, candidate)
        assert changes["wins"] == 2
        assert changes["ties"] == 1
        assert changes["delta"] == pytest.approx(0.1)
        with pytest.raises(ValueError, match="unmatched inventories"):
            paired(base, {0: 0.1, 1: 0.2, 3: 0.5})
