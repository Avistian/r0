"""Classifier ID is a label, never a shape quota or a margin."""

import unittest

import pytest
from weight_lock import choose_weight, read_scores


class WeightLock(unittest.TestCase):
    def test_control_eligible_and_zero_budget_excluded(self):
        a = (6, 9, 12, 12, 0)
        b = (6, 9, 12, 12, 3562)
        c = (0, 9, 12, 12, 3562)
        p = [{a: (0.86, 0.81), b: (0.9, 0.85), c: (1.0, 1.0)} for _ in range(24)]
        p[-1][b] = (0.849, 0.85)
        assert choose_weight(p)["primary"] == a
        assert choose_weight(p)["common"] == 2
        with pytest.raises(ValueError, match="development"):
            choose_weight(p[:23])

    def test_lower_tenth_and_identity(self):
        key = (6, 9, 12, 12, 0)
        row = dict(
            wide=6,
            narrow=9,
            masked=12,
            tail=12,
            policy=0,
            classification=0.9,
            classification_q10=0.83,
            regression=0.81,
            regression_q10=0.85,
        )
        assert read_scores([row], {key}) == {key: (0.83, 0.81)}
        for rows in ([row, row], [], [dict(row, policy=1)]):
            with pytest.raises(ValueError, match="grid"):
                read_scores(rows, {key})
