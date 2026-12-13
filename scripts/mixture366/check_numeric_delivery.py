"""Refuse receipts with changed order, corrupted bytes or a mismatched checkpoint."""

import tempfile
import unittest
from pathlib import Path

import pytest
from numeric_delivery import Entry, Schedule, checked, reader


class Recovery(unittest.TestCase):
    def setUp(self):
        self.items = tuple(Entry(str(i), "graph", f"{i:064x}", 123) for i in range(8))

    def test_schedule_binds_order_bytes_and_unique_ids(self):
        plan = Schedule(self.items)
        assert plan.identity != Schedule(self.items[::-1]).identity
        changed = Entry("0", "graph", "f" * 64, 123)
        assert plan.identity != Schedule((changed, *self.items[1:])).identity
        with pytest.raises(ValueError, match="duplicate"):
            Schedule(self.items * 2)

    def test_cursor_cannot_cross_schedule_or_batch_boundary(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            a = reader(Schedule(self.items), folder, folder / "events", 1, 1)
            b = reader(Schedule(self.items[::-1]), folder, folder / "other", 2, 4)
            try:
                with pytest.raises(ValueError, match="cursor mismatch"):
                    a.restore(dict(a.state_dict(), cursor=1))
                with pytest.raises(ValueError, match="identity"):
                    b.restore(a.state_dict())
            finally:
                a.close()
                b.close()

    def test_same_size_corruption_fails_before_decode(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            (folder / "0.npz").write_bytes(b"x" * 123)
            with pytest.raises(ValueError, match="payload mismatch"):
                checked(folder, self.items[0])
