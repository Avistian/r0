"""A tied policy survives, and a failed dominator cannot hide an eligible policy."""

import unittest

import pytest
from shape_board import aggregate, panel


def entry(x, q=0.86):
    return dict(
        classification=0.87,
        classification_q10=q,
        regression=0.82,
        regression_q10=0.8,
        **{"OpenML_" + str(i): x for i in range(9)},
        **{"coarse_" + str(i): x for i in range(9)},
    )


class Board(unittest.TestCase):
    def test_ties_and_restricted_frontier(self):
        a, b, c, d, e = [(x, 0, 0, 0) for x in range(5)]
        p = {a: entry(2), b: entry(2), c: entry(1), d: entry(3)}
        other = {**p, d: entry(3, 0.849), e: entry(5)}
        rows, counts = aggregate([p, other])
        assert counts["common"] == 4
        assert counts["passing"] == 3
        assert [r["mean_fine_all"] for r in rows] == [0, 0, 0, 1]
        assert [r["floor_coarse_passing"] for r in rows] == [1, 1, 0, 0]
        with pytest.raises(ValueError, match="no common"):
            aggregate([p, {e: entry(5)}])
        with pytest.raises(ValueError, match="invalid metric"):
            aggregate([{a: entry(float("nan"))}])

    def test_panel_rejects_mismatched_policy(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "cross0"
            folder.mkdir()
            for tag in ("", "-fine", "-classification", "-regression"):
                (folder / f"37200{tag}.csv").write_text(
                    f"wide,narrow,masked,tail,x\n{int(tag == '-fine')},0,0,0,1\n"
                )
            with pytest.raises(ValueError, match="unmatched keys"):
                panel(Path(tmp), 0, 37200)
