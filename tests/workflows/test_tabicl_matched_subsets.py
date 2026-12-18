"""Local verification for novel_queries."""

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
    return import_module("novel_queries")


def test_matched_slices_bind_to_the_selected_training_sources(
    study: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    scores = import_module("matched_scores")
    freeze = import_module("matched_freeze")
    synthetic = import_module("mixture367.blend_schedule")
    control = ["10000", "typed"]
    original = study.loader(tmp_path, "paper", control, None)
    assert original.func is study.record
    assert original.args == (tmp_path, "paper")
    assert set(synthetic.VERSIONS) <= set(study.MIXES)
    key = "a" * 64
    marker = {"original_index": "b" * 64}

    def check(folder: Path, digest: str) -> dict[str, str]:
        assert folder == tmp_path / "frozen"
        if digest != key:
            raise ValueError("unexpected frozen study")
        return marker

    monkeypatch.setattr(freeze, "read_seal", check)
    reviewed = study.loader(tmp_path, "paper", [*control, *synthetic.VERSIONS], key)
    assert reviewed.func is scores.training
    assert reviewed.args == (tmp_path, marker, key)
    with pytest.raises(ValueError, match="unexpected frozen study"):
        study.loader(tmp_path, "paper", [*control, "search"], "f" * 64)


def test_no_mixing_fresh_and_unverified_studies(study: ModuleType, tmp_path: Path) -> None:
    for name in ("blend", "more", "pair", "search"):
        with pytest.raises(ValueError, match="seal"):
            study.loader(tmp_path, "paper", ["10000", name], None)
        with pytest.raises(ValueError, match="paper"):
            study.loader(tmp_path, "cpu", ["10000", name], "a" * 64)
    for name in ("native45", "history-nine", "codes", "invalid"):
        with pytest.raises(ValueError, match="matched"):
            study.loader(tmp_path, "paper", ["10000", name, "search"], "a" * 64)
