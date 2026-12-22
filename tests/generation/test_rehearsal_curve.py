"""Comparable monitoring points stay on a fixed context even across stage boundaries."""

import sys
from importlib import import_module
from pathlib import Path
from typing import Any

import pytest


@pytest.fixture
def curve(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("rehearsal.curve")


def test_curve_spans_every_accepted_training_input(curve: Any) -> None:
    points = curve.points()
    assert points[0] == ("A", 0, 0)
    assert points[1] == ("A", 10000, 10000)
    assert points[-1] == ("C", 2400, 1_000_000)
    assert points[-3] == ("B", 16400, 997600)
    assert ("A", 981200, 981200) in points
    assert len({n for _, _, n in points}) == 36


def test_partial_history_cannot_be_called_a_reference(tmp_path: Path, curve: Any) -> None:
    with pytest.raises(ValueError, match="not scored"):
        curve.export(tmp_path, tmp_path / "missing.csv", complete=True)
    assert not (tmp_path / "missing.csv").exists()
