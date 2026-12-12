"""Restrict a secondary ranking to broad, class-stratified deliveries."""

import unittest

from dense import choose


class Dense(unittest.TestCase):
    def test_require_broad_support_and_keep_failures(self):
        small = (36, 9, 12, 12, 8174)
        broad = (48, 9, 12, 12, 0)
        largest = (60, 9, 12, 12, 6954)
        panels = [
            {small: (0.94, 0.95), broad: (0.87, 0.88), largest: (0.89, 0.9)} for _ in range(24)
        ]
        panels[-1][largest] = (0.8499, 0.9)
        result = choose(panels)
        assert result["common"] == 2
        assert result["primary"] == broad
        panels[0][broad] = (0.84, 0.9)
        assert not choose(panels)["all_pass"]
