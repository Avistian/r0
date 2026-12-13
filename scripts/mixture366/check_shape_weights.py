"""Preserve original role quotas after mandatory supplemental reservations."""

import unittest

import numpy as np
import pytest
from shape_weights import reserve


class Weights(unittest.TestCase):
    def test_deduct_in_order(self):
        ranks = [np.arange(320), np.arange(320, 460), np.arange(460, 900)]
        roles = [0] * 320 + [1] * 140 + [2] * 440 + [1, 2, 2]
        result = reserve(ranks, np.array(roles), np.array([900, 901, 902]))
        assert result.tolist() == list(range(280)) + list(range(320, 415)) + list(
            range(460, 754)
        ) + [900, 901, 902]
        with pytest.raises(ValueError, match="quota"):
            reserve([ranks[0][:279], *ranks[1:]], np.array(roles), np.array([900, 901, 902]))
