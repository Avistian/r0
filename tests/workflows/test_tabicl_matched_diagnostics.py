"""Local verification for matched_diagnostics."""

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
    return import_module("matched_diagnostics")


def test_integrity_of_candidate_survives_the_label_free_report(study: ModuleType) -> None:
    row = dict(identity="sample", sha256="file", source_sha256="source", task_type="binary")
    record = dict(row, accepted=True, task="classification", effective="binary")
    assert study.context_draw([row], [{"obs": record}], set()) == [record]
    with pytest.raises(ValueError, match="overlap"):
        study.context_draw([row], [{"obs": record}], {"file"})
    with pytest.raises(ValueError, match="training inputs"):
        study.context_draw([row], [{"obs": dict(record, source_sha256="other")}], set())
    with pytest.raises(ValueError, match="different task"):
        study.context_draw([row], [{"obs": dict(record, effective="multiclass")}], set())


def test_prior_panel_must_still_reproduce_the_same_results(study: ModuleType) -> None:
    old = {"anchor": 0.41, "fresh": 0.6}
    current = {"anchor": 0.41, "fresh": 0.6, "new": 0.7}
    study.verify(current, old, ("anchor", "fresh"))
    with pytest.raises(ValueError, match="reference"):
        study.verify(dict(current, fresh=0.61), old, ("anchor", "fresh"))
