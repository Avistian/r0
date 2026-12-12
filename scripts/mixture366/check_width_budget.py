"""Reproduce the second inventory's one-table shortage."""

import unittest

import pytest
from width_audit import budget


class WidthBudget(unittest.TestCase):
    def test_strict_refusal_and_balanced_fallback(self):
        rows = [
            dict(width=w, task=t, accepted=i < n)
            for w, t, n in [
                (4, "regression", 7),
                (4, "classification", 19),
                (96, "regression", 27),
                (96, "classification", 58),
            ]
            for i in range(60)
        ]
        with pytest.raises(ValueError, match="insufficient accepted pool"):
            budget(rows, False)
        assert budget(rows, True) == (957, 21, 30)
        rows[7]["accepted"] = True
        assert budget(rows, False) == budget(rows, True) == (954, 24, 30)
        assert budget([], True) == (1008, 0, 0)
