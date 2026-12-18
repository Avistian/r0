"""Local verification for training_codes."""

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
    return import_module("training_codes")


def test_binary_recovery_changes_only_the_displayed_task(study: ModuleType) -> None:
    table = dict(arm="native", task_type="multiclass", source_sha256="q")
    assert study.identify(table, "10000", {("native", "q"): "binary"}) == "NB"
    assert table["task_type"] == "multiclass"
    with pytest.raises(ValueError, match="effective"):
        study.identify(table, "10000", {("native", "q"): "regression"})


@pytest.mark.parametrize(
    ("origin", "code"),
    [("fresh", "G"), ("supplement", "G"), ("rare", "G"), ("nine-wide", "T")],
)
def test_graph_and_other_tables_use_the_published_source(
    study: ModuleType, origin: str, code: str
) -> None:
    table = dict(identity="sample", slot=3, task_type="binary", source_sha256="q", sha256="d")
    sources = {"q": dict(table, origin=origin)}
    assert study.identify(table, "blend", sources) == code + "B"
    with pytest.raises(ValueError, match="publication"):
        study.identify(dict(table, slot=4), "blend", sources)
    with pytest.raises(ValueError, match="publication"):
        study.identify(dict(table, identity="another"), "blend", sources)
