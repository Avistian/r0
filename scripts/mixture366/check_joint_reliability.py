"""Only the planned reserved sample can establish a fixed-sample bound."""

import unittest

import pytest
from joint_reliability import lower, reliability


class Reliability(unittest.TestCase):
    def test_exact_extremes(self):
        assert lower(36, 36) == pytest.approx(0.05 ** (1 / 36))
        assert lower(0, 36) == 0
        assert lower(35, 36) < lower(36, 36)
        with pytest.raises(ValueError, match="success count"):
            lower(37, 36)

    def test_missing_block(self):
        blocks = {i: {"balanced": {"pass": True}, "control": {"pass": True}} for i in range(12, 48)}
        result = reliability(blocks)
        assert result["status"] == "complete"
        assert result["balanced"]["lower95"] > 0.90
        del blocks[23]
        assert reliability(blocks) == {"status": "incomplete"}
        blocks[0] = blocks[12]
        with pytest.raises(ValueError, match="reserved"):
            reliability(blocks)
