"""Refuse incomplete, metadata-only or mixed-policy passes."""

import unittest

from shape_decision import verdict


class Decision(unittest.TestCase):
    def test_each_gate_is_required(self):
        common = dict(
            synthetic=True,
            volume=True,
            source=True,
            real=True,
            speed=True,
            regression=True,
            metadata=True,
            complete=True,
            shares=True,
        )
        assert verdict(common) == "GO"
        for k in common:
            assert verdict({**common, k: False}) == "HOLD"
            assert verdict({**common, k: None}) == "HOLD"
            assert verdict({key: value for key, value in common.items() if key != k}) == "HOLD"
