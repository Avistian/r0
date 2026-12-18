"""Local verification for matched_freeze."""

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
    return import_module("matched_freeze")


def test_roles_require_identical_physical_data_for_every_repeated_letter(study: ModuleType) -> None:
    a = dict(origin="equal-weight", role="EET", slot=42, source_sha256="a", sha256="x")
    b = dict(origin="nine-wide", role="EET", slot=42, source_sha256="b", sha256="y")
    study.shared((a, a, b))
    with pytest.raises(ValueError, match="pairing"):
        study.shared((a, dict(a, sha256="new"), b))
    with pytest.raises(ValueError, match="pairing"):
        study.shared((a, a, dict(b, source_sha256="a")))
    with pytest.raises(ValueError, match="pairing"):
        study.shared((a, a, dict(b, slot=45)))


def test_control_guard_includes_unchanged_sources_with_new_masks(study: ModuleType) -> None:
    assert study.replaced({"a", "b", "c"}, {"blend": {"b", "c", "d"}}) == {"blend": 1}
    with pytest.raises(ValueError, match="unequal"):
        study.replaced({"a", "b", "c"}, {"blend": {"b", "c"}})


def test_compact_proof_changes_when_one_input_changes(study: ModuleType) -> None:
    first = study.digest([{"x": 1, "z": 2}])
    assert first == study.digest([{"z": 2, "x": 1}])
    assert first != study.digest([{"x": 1, "z": 3}])
    with pytest.raises(ValueError, match="JSON"):
        study.digest([{"x": float("nan")}])
