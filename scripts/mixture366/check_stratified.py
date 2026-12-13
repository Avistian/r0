"""One fixed nominal-width schedule. Selection precedes all filtering."""

import unittest
from collections import Counter

from stratified import draw_ids


class Stratified(unittest.TestCase):
    def test_equal_bands(self):
        seen = set()
        for j in range(48):
            ids = draw_ids(j)
            assert ids == sorted(set(ids))
            assert not seen.intersection(ids)
            seen.update(ids)
            assert Counter(i % 4 for i in ids if i % 3) == dict.fromkeys(range(4), 198)
            assert Counter(i % 4 for i in ids if not i % 3) == dict.fromkeys(range(4), 90)
            assert all((i - 201600 - 7200 * j) % 3600 >= 2400 for i in ids)

    def test_reserved_outputs_are_separate_from_source_inventories(self):
        from pathlib import Path

        from shape_confirm import result_directory

        root = Path("experiment")
        for j in range(12, 48):
            assert result_directory(root, "balanced", j) == root / f"balanced-confirm{j}"
            assert result_directory(root, "history", j) == root / f"history{j}"

    def test_interactions_replay_the_same_target_and_check_identity(self):
        from pathlib import Path
        from types import SimpleNamespace
        from unittest.mock import patch

        import history_interactions as audit

        row = dict(
            address=1,
            operation="native",
            task="classification",
            family="graph",
            identity="ok",
            sha256="input",
        )
        table = SimpleNamespace(accepted=True, identity="ok", x="x", y="y", context=3)
        with (
            patch.object(audit, "native", return_value=({"sha256": "input"}, "x", "y")),
            patch.object(audit, "TrainingMixture") as model,
            patch.object(audit, "curved", return_value="new") as transform,
            patch.object(audit, "probe", return_value=42),
        ):
            observer = model.return_value.observe
            observer.return_value = table
            assert audit.routed(Path("bank"), row) == 42
            transform.assert_not_called()
            observer.assert_called_with(1, "x", "y")
            row["operation"] = "curve"
            assert audit.routed(Path("bank"), row) == 42
            observer.assert_called_with(1, "x", "new")
            row["identity"] = "another"
            import pytest

            with pytest.raises(ValueError, match="unmatched routed task"):
                audit.routed(Path("bank"), row)

    def test_concentrated_widths_preserve_preassigned_role_and_task_counts(self):
        from concentrated import SLOTS, priority
        from wide_joint import jobs

        assert len(set(SLOTS)) == len(SLOTS) == 24
        for j in (0, 24, 47):
            bank = jobs(j)

            def counts(records):
                return Counter(
                    (i % 3 == 0, family == "graph-augmented") for i, family, _, _ in records
                )

            selected = [bank[i] for i in SLOTS]
            assert counts(selected) == counts(bank[:24])
            assert sum(i % 3 != 0 and w == 96 for i, _, _, w in selected) == 10
        rows = [
            dict(address=i, task="classification", accepted=i != 1, features={"width": w})
            for i, w in enumerate([256, 96, 60, 94, 98])
        ]
        assert [r["address"] for r in priority(rows, "classification")] == [3, 4, 0]

    def test_followup_reporting_excludes_previously_opened_blocks(self):
        from history_report import report_blocks

        assert list(report_blocks(False, focus=True)) == list(range(24, 48))
        assert list(report_blocks(True, focus=True)) == list(range(12))
        assert list(report_blocks(False, focus=False)) == list(range(12, 48))
