"""Revised split inventories must bind the recipe, order and exact delivery ledger."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from numeric_delivery import Entry, Schedule


class Split(unittest.TestCase):
    def test_schedule_cannot_resume_as_another_recipe(self):
        items = (Entry("a", "graph", "b" * 64, 44),)
        assert Schedule(items).identity != Schedule(items, recipe="c" * 64).identity
        with pytest.raises(ValueError, match="recipe"):
            Schedule(items, recipe="short")

    def test_wrong_ledger_rejected_before_publication(self):
        from split_delivery import pinned

        with TemporaryDirectory() as name:
            path = Path(name) / "delivery.csv"
            path.write_text("address,identity,accepted,delivered\n1,a,1,1\n")
            with pytest.raises(ValueError, match="ledger"):
                pinned(48, path)

    def test_standalone_reader_requires_external_schedule_digest(self):
        from split_delivery import standalone

        with TemporaryDirectory() as name:
            folder = Path(name)
            (folder / "ready").mkdir()
            (folder / "ready/schedule.json").write_text("untrusted")
            with pytest.raises(ValueError, match="schedule digest"):
                standalone(folder, "0" * 64)
