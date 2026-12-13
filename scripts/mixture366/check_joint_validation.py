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
        for i in (-1, 64):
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


class Extension(unittest.TestCase):
    def test_new_references_exclude_all_previous_and_supplemental_addresses(self):
        starts = []
        for j in range(48, 64):
            phase, offsets = partition(j)
            assert phase == "extension"
            starts.extend(x + 3600 for x in offsets.values())
        assert starts == list(range(720000, 835200, 3600))

    def test_move_two_supplements_but_preserve_the_fixed_total(self):
        from paired_shapes import split

        key = (9, 3, 3, 6, 264)
        assert split(key, 0) == (6, 2, 1, 3)
        assert split(key, 1) == (3, 1, 2, 3)
        assert tuple(a + b for a, b in zip(split(key, 0), split(key, 1), strict=True)) == key[:4]
        with pytest.raises(ValueError, match="frozen"):
            split((12, 3, 3, 6, 264), 0)

    def test_both_policies_keep_their_reserved_task_counts(self):
        from paired_recount import verify_shapes

        rows = []
        for task, counts in zip(
            ("classification", "regression"), ((6, 2, 1, 3), (3, 1, 2, 3)), strict=True
        ):
            for op, n in zip(("wide", "narrow", "masked", "tail"), counts, strict=True):
                rows.extend(
                    dict(task=task, operation=op, address=605760 if op == "wide" else 656160)
                    for _ in range(n)
                )
        verify_shapes(rows, "primary")
        with pytest.raises(ValueError, match="shape reservations"):
            verify_shapes(rows, "nine")

    def test_paired_report_refuses_an_unmatched_proposal_ledger(self):
        from paired_report import changes

        records = [
            dict(address=i, identity=str(i), accepted=1, delivered=int(i < 1008))
            for i in range(1200)
        ]
        other = [dict(r, delivered=int(2 <= r["address"] < 1010)) for r in records]
        assert changes(records, other) == 2
        other[-1]["accepted"] = 0
        with pytest.raises(ValueError, match="different proposals"):
            changes(records, other)

    def test_feature_advantage_uses_inventory_not_individual_resamples(self):
        from paired_results import paired_differences

        left = [dict(block=j, seed=2 * j + i, metric=2 * j + i) for j in (0, 1) for i in (0, 1)]
        right = [dict(r, metric=1) for r in reversed(left)]
        assert paired_differences(left, right, "metric") == [-0.5, 1.5]
        with pytest.raises(ValueError, match="unpaired"):
            paired_differences(left, right[:-1], "metric")
