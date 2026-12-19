"""Local verification for matched_supply."""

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
    return import_module("matched_supply")


def test_history_and_nine_wide_overlap_has_one_stable_owner(study: ModuleType) -> None:
    seen: set[str] = set()
    for i in range(60):
        key = f"{i:064x}"
        owner = study.owner(key, ["history", "nine-wide"])
        assert owner == study.owner(key, ["nine-wide", "history"])
        seen.add(owner)
    assert seen == {"history", "nine-wide"}
    key = "0" * 64
    with pytest.raises(ValueError, match="overlap"):
        study.owner(key, ["history", "native"])
    with pytest.raises(ValueError, match="overlap"):
        study.owner(key, ["fresh", "fresh"])


def test_third_probe_does_not_change_selection(study: ModuleType) -> None:
    identity = {"identity": "a", "sha256": "b", "source_sha256": "c"}
    obs = dict(identity, effective="binary", categorical=1)
    first = dict(baseline=0.4, loss=0.1, reduction=0.75, split=0.2)
    samples = [first] * 3
    primary = study.contrast.aggregate(samples)
    data = dict(identity, task="binary", primary=primary, samples=samples, categories=1, targets=2)
    original = study.signal(obs, data)
    alternate = [first, first, dict(first, loss=0.5, reduction=-0.25, split=-0.1)]
    assert original == study.signal(obs, dict(data, samples=alternate))
    assert "samples" not in original
    with pytest.raises(ValueError, match="primary"):
        study.signal(obs, dict(data, samples=alternate[::-1]))
    with pytest.raises(ValueError, match="categorical"):
        study.signal(obs, dict(data, categories=0))
