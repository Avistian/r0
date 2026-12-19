"""Audit cohort ordering independently of a payload checksum's sort order."""

import sys
from importlib import import_module
from pathlib import Path
from types import ModuleType, SimpleNamespace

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
    return import_module("context_grid")


def option(arm: str, selection: str, physical: str) -> SimpleNamespace:
    return SimpleNamespace(
        base=SimpleNamespace(arm=arm, key=selection * 64, obs={"source_sha256": physical * 64})
    )


def test_changes_in_hash_values_and_input_order_cannot_choose_the_source(study: ModuleType) -> None:
    def selected(first: str, second: str, *, reverse: bool = False) -> list[tuple[str, str]]:
        items = [
            option("history", "3", first),
            option("nine-wide", "4", first),
            option("native", "2", second),
        ]
        chosen = study.assign(items[::-1] if reverse else items)
        return [(s.base.arm, s.base.key) for s in chosen]

    original = selected("f", "a")
    assert original[0] == ("native", "2" * 64)
    assert len(original) == 2
    assert original == selected("5", "e", reverse=True)


def test_checks_duplicate_provenance_and_context_keys(study: ModuleType) -> None:
    with pytest.raises(ValueError, match="physical overlap"):
        study.assign([option("native", "b", "a"), option("history", "c", "a")])
    with pytest.raises(ValueError, match="context key"):
        study.assign([option("native", "b", "a"), option("native", "b", "d")])


def test_distinguish_reused_sources_files_and_positions(study: ModuleType) -> None:
    original = [dict(source_sha256=c, sha256=c.upper()) for c in "abcd"]
    replay = [dict(source_sha256=c, sha256=c.upper()) for c in "acbe"]
    replay[2]["sha256"] = "changed-mask"
    assert study.overlap(original, replay) == {"sources": 3, "files": 2, "same_position": 1}
    with pytest.raises(ValueError, match="duplicate"):
        study.overlap(original, [replay[0]] * 4)
