"""Protect the synthetic training split and the decision to enter confirmation."""

import unittest

import pytest


class Fit(unittest.TestCase):
    def test_keep_both_references_out_of_their_own_fit(self):
        from crossfit import fit_blocks

        for j in range(12):
            assert set(fit_blocks(j)) == set(range(12)) - {j}
        for j in range(32, 48):
            assert set(fit_blocks(j)) == set(range(12))
        for j in (-1, 12, 31, 48):
            with pytest.raises(ValueError, match="split"):
                fit_blocks(j)

    def test_require_both_margin_gains_and_all_references(self):
        from crossfit import advance

        choice = dict(worst=0.02, mean=0.03, passing=24, panels=24, quality=True)
        assert advance(choice, [0.01] * 24)
        assert not advance(choice, [0.02] * 24)
        assert not advance(choice, [0.01] + [0.04] * 23)
        assert not advance(dict(choice, passing=23), [0.01] * 24)
        assert not advance(dict(choice, quality=False), [0.01] * 24)
        assert not advance(choice, [0.01] * 23)

    def test_rounding_the_prior_does_not_create_an_improvement(self):
        from crossfit import exact_margin

        result = dict(
            after={"classification": dict(n=536, coverage=0.871269)},
            sensitivity={"classification": dict(q10=0.8561565)},
        )
        assert exact_margin(result, "classification", 0.85) == pytest.approx(0.00615671641791049)

    def test_reserved_admission_rejects_wrong_fit_and_non_advancing_rules(self):
        from reduced_confirm import verify_fit

        files = {
            f"bank{i}/{s}/{tag}.jsonl": "hash"
            for i in range(12)
            for s in (37200 + i * 20, 37210 + i * 20)
            for tag in ("anchor", "baseline")
        }
        choice = {"advance": True, "extended": files}
        verify_fit(choice, 32, files)
        with pytest.raises(ValueError, match="not eligible"):
            verify_fit(dict(choice, advance=False), 32, files)
        with pytest.raises(ValueError, match="training"):
            verify_fit(choice, 32, {})
        with pytest.raises(ValueError, match="split"):
            verify_fit(choice, 31, files)
        with pytest.raises(ValueError, match="training"):
            verify_fit(choice, 0, files)

    def test_decision_and_interactions_share_the_same_reserved_split(self):
        from history_report import report_blocks
        from shape_decision import first_reserved

        assert first_reserved("reduced") == 32
        assert first_reserved("concentrated") == 24
        assert first_reserved("balanced") == 12
        assert list(report_blocks(False, focus=True, reduced=True)) == list(range(32, 48))
