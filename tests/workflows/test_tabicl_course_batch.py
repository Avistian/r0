"""Local verification for course_batch."""

import sys
from importlib import import_module
from pathlib import Path
from types import ModuleType

import pytest


@pytest.fixture
def study(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    root = Path(__file__).parents[2]
    paths = [
        "docs/verification/issue367/tabicl",
        "scripts/mixture366",
        "scripts/mixture367",
        "scripts",
    ]
    monkeypatch.setattr(sys, "path", [*(str(root / p) for p in paths), *sys.path])
    return import_module("course_batch")


def test_compact_cells_are_typed_and_exact(study: ModuleType) -> None:
    text = ("oak", "9007199254740993")
    result = study.cells([0, 1, 2, 3], [0.0, 4.5, 1.0, 0.0], text)
    assert result == [None, 4.5, 9007199254740993, "oak"]
    with pytest.raises(ValueError, match="unexpected"):
        study.cells([4], [1.0], text)


def test_later_views_follow_physical_identity(study: ModuleType) -> None:
    visits = study.addresses([list(range(4)), [1, 0, 3, 2], [3, 2, 1, 0], [1, 2, 3, 0]])
    assert visits == [[0, 5, 11, 15], [1, 4, 10, 12], [2, 7, 9, 13], [3, 6, 8, 14]]


@pytest.mark.parametrize("arm", ["../native", "/history", "other"])
def test_only_named_synthetic_pools(study: ModuleType, arm: str) -> None:
    with pytest.raises(ValueError, match="synthetic source"):
        study.source({"arm": arm, "identity": "a" * 64})


def test_valid_sources(study: ModuleType) -> None:
    for arm in ("native", "history", "nine-wide", "equal-weight"):
        assert study.source({"arm": arm, "identity": "a" * 64}) == arm
    assert study.source({"slot": 21, "identity": "a" * 64}) == "selected"
    with pytest.raises(ValueError, match="synthetic source"):
        study.source({"slot": 1, "identity": "../incomplete"})
