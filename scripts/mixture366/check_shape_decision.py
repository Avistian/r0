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

    def test_require_the_same_single_inventory_for_volume_and_shapes(self):
        from shape_decision import v5_volume

        row = dict(delivered=1008, attempts=1200, wide=12, narrow=8, masked=18, dependent_masks=3)
        assert v5_volume([row, row])
        assert not v5_volume([])
        for key, value in (
            ("delivered", 999),
            ("attempts", 2400),
            ("wide", 0),
            ("narrow", 0),
            ("dependent_masks", 0),
        ):
            assert not v5_volume([row, dict(row, **{key: value})])
