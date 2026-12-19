"""Local verification for matched_bank."""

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
    return import_module("matched_bank")


def test_rejects_bad_support_even_when_overall_diversity_passes(study: ModuleType) -> None:
    row = dict(classes=3, observed_classes=3, window_min=384, distinct=1536, features={"width": 2})
    assert study.exclusion(row) is None
    assert study.exclusion(dict(row, observed_classes=2)) == "vocabulary"
    assert study.exclusion(dict(row, distinct=1535)) == "diversity"
    assert study.exclusion(dict(row, window_min=383)) == "diversity"
    assert study.exclusion(dict(row, features={"width": 193})) == "width"


def test_mask_policy_is_nested_and_physical_source_bound(study: ModuleType) -> None:
    keys = [f"{i:064x}" for i in range(512)]
    small = {k for k in keys if study.variant(k, 6)}
    large = {k for k in keys if study.variant(k, 28)}
    assert small < large < set(keys)
    assert 73 < len(large) < 201
    assert {study.variant(k, 28)[0] for k in large} == {"random", "conditional"}
    assert {study.variant(k, 28)[1] for k in large} == {0.004, 0.025, 0.10, 0.26}
    assert all(study.variant(k, 6) == study.variant(k, 28) for k in small)
    with pytest.raises(ValueError, match="percentage"):
        study.variant(keys[0], 29)


def test_separate_candidate_and_control_columns(study: ModuleType) -> None:
    base = dict(identity="a", source_sha256="b", sha256="c", classes=2, effective="binary")
    probe = dict(identity="a", source_sha256="b", sha256="c", task="binary", categories=2)
    study.agree(base, probe)
    with pytest.raises(ValueError, match="different"):
        study.agree(base, dict(probe, source_sha256="other"))
    with pytest.raises(ValueError, match="different"):
        study.agree(base, dict(probe, task="multiclass"))
