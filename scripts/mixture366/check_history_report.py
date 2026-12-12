"""Count pairs within one source inventory as one paired observation."""

import unittest

import pytest
from history_report import describe


class Paired(unittest.TestCase):
    def test_inventory_means(self):
        result = describe([[3, -3], [2, 4], [-3, 1]])
        assert result["wins"] == 1
        assert result["ties"] == 1
        assert result["losses"] == 1
        assert result["worst"] == -1
        assert result["mean"] == 2 / 3
        with pytest.raises(ValueError, match="paired"):
            describe([[3, 4, 5]])
