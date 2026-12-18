"""Local verification for matched_publish."""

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
    return import_module("matched_publish")


def test_aliases_are_checked_by_bytes_and_class_order(study: ModuleType) -> None:
    base = dict(identity="a" * 64, sha256="b" * 64, classes=2, slot=768, task_type="binary")
    key = study.check_id(base)
    assert key != study.check_id(dict(base, sha256="c" * 64))
    changed = False
    for i in range(1, 10):
        if key != study.check_id(dict(base, slot=768 + 3 * i)):
            changed = True
    assert changed
    for k in (3, 10):
        with pytest.raises(ValueError, match="class"):
            study.check_id(dict(base, classes=k))


def test_link_checks_before_binding_and_rejects_foreign_paths(
    study: ModuleType, tmp_path: Path
) -> None:
    src = tmp_path / "table"
    dest = tmp_path / "bound"
    data = b"example"
    src.write_bytes(data)
    valid = study.sha(data)
    with pytest.raises(ValueError, match="digest"):
        study.bind(src, dest, "0" * 64)
    assert not dest.exists()
    other = tmp_path / "other"
    other.symlink_to(src)
    with pytest.raises(ValueError, match="path"):
        study.bind(other, dest, valid)
    study.bind(src, dest, valid)
    assert dest.read_bytes() == data
    with pytest.raises(FileExistsError):
        study.bind(src, dest, valid)


def test_packed_validation_rejects_incorrect_total(study: ModuleType) -> None:
    obs = dict(
        tables=10000,
        features=150000,
        categories=60000,
        typed=7500,
        wide=300,
        windows=40000,
        query_targets=10240000,
        binary=3334,
        multiclass=3333,
        regression=3333,
    )
    profile = dict(columns=150000, counts=dict(typed=7500, wide=300))
    study.check_totals(obs, profile)
    for k in ("tables", "features", "typed", "windows", "query_targets", "wide", "binary"):
        with pytest.raises(ValueError, match="exposure"):
            study.check_totals({**obs, k: obs[k] - 1}, profile)
