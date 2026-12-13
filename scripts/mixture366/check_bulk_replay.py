"""Fresh proposals must reproduce all decisions, including the rejected draws."""

import unittest

import pytest


class Bulk(unittest.TestCase):
    def test_compare_every_proposal(self):
        from bulk_replay import verify

        rows = [
            dict(address=i, identity=str(i), accepted=i != 1, delivered=i > 1) for i in range(1200)
        ]
        verify(rows, rows)
        for field in ("identity", "accepted", "delivered", "address"):
            changed = rows.copy()
            changed[1] = dict(
                changed[1],
                **{field: 2 if field == "address" else "other" if field == "identity" else 1},
            )
            with pytest.raises(ValueError, match="proposal"):
                verify(rows, changed)
        with pytest.raises(ValueError, match="proposal"):
            verify(rows[:-1], rows[:-1])

    def test_select_ledger_from_the_actual_evaluation_split(self):
        from bulk_replay import ledger_name

        assert ledger_name(32) == "reduced32"
        assert ledger_name(47) == "reduced47"
        assert ledger_name(48) == "paired48"
        assert ledger_name(63) == "paired63"
        for j in (31, 64):
            with pytest.raises(ValueError, match="reserved"):
                ledger_name(j)

    def test_saturation_checks_reuse_exactly_the_same_three_inventories(self):
        from bulk_scale import ORDER, plan

        assert plan(None) == ORDER
        assert plan(0) == {48: (12, 8), 49: (8, 12), 50: (12, 8)}
        assert plan(12) == {48: (12,), 49: (12,), 50: (12,)}
        assert plan(16) == {48: (16,), 49: (16,), 50: (16,)}

    def test_linux_sampling_counts_forked_children_once_and_handles_exit(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from bulk_scale import sample

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for pid, kib, children in (("11", 100, "12 13"), ("12", 70, "14"), ("14", 50, "")):
                folder = root / pid
                thread = folder / "task" / pid
                thread.mkdir(parents=True)
                (thread / "children").write_text(children)
                (folder / "smaps_rollup").write_text(
                    f"Rss: 1000 kB\nPss: {kib} kB\nPss_Anon: 10 kB\n"
                )
            assert sample(11, root) == (3, 220 * 1024)
            assert sample(99, root) == (0, 0)
