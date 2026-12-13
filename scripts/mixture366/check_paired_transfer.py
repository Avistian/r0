"""Whole-cell exclusions on paired proposals precede all fit ranking."""

import unittest

import pytest
from effective import RESERVED
from paired_transfer import separate


class Holdout(unittest.TestCase):
    def test_reserved_supplements_never_enter_fit_even_if_previously_selected(self):
        rows = [
            dict(
                family=f,
                task=t,
                width=w,
                address=i,
                identity=f,
                sha256=f,
                accepted=True,
                delivered=True,
            )
            for i, (f, t, w) in enumerate(RESERVED)
        ]
        ordinary = dict(rows[0], family="additive", address=10, identity="new", sha256="new")
        fit, held = separate(([ordinary, *rows[:2]], [], rows[2:]))
        assert fit == [[ordinary], [], []]
        assert [r["address"] for r in held] == [0, 1, 2, 3]
        with pytest.raises(ValueError, match="duplicate"):
            separate(([ordinary], rows, [dict(ordinary, address=11)]))
        with pytest.raises(ValueError, match="missing reserved"):
            separate(([ordinary], rows[:-1], []))

    def test_one_new_address_per_held_cell_preserves_task_and_changes_width(self):
        from transfer_reserve import holdouts, replacement

        seen = set()
        for j in range(48, 64):
            for k, (_, t, w) in enumerate(RESERVED):
                i = replacement(j, k, t, w)
                assert i not in seen
                assert (i % 3 == 0) == (t == "regression")
                assert (8, 16, 32, 64)[i % 4] == {8: 16, 16: 32, 32: 16, 64: 32}[w]
                seen.add(i)
        independent = holdouts()
        assert len(independent) == len({i for i, _, _, _ in independent}) == 256
        assert seen.isdisjoint(i for i, _, _, _ in independent)
        for i, f, t, w in independent:
            assert (f, t, w) in RESERVED
            assert (i % 3 == 0) == (t == "regression")
            assert (8, 16, 32, 64)[i % 4] == w

    def test_substitute_in_place_without_retaining_held_identifiers(self):
        from transfer_reserve import substitute

        f, t, w = RESERVED[0]
        r = dict(
            family=f,
            task=t,
            width=w,
            address=1,
            operation="tail",
            identity="a",
            sha256="aa",
            accepted=True,
            delivered=True,
        )
        s = dict(r, width=16, address=2, replaces=1, identity="b", sha256="bb")
        assert substitute([[], [], [r]], [s]) == [[], [], [s]]
        for changed in (
            [],
            [s, s],
            [dict(s, width=w)],
            [dict(s, operation="masked")],
            [dict(s, sha256="aa")],
        ):
            with pytest.raises(ValueError, match="substitution"):
                substitute([[], [], [r]], changed)
