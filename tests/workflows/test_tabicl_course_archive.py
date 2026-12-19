"""Local verification for course_archive."""

import sys
from importlib import import_module
from pathlib import Path
from types import ModuleType
from typing import Any
from unittest.mock import Mock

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
    return import_module("course_archive")


def example() -> dict[str, Any]:
    import hashlib

    names = ("10000", "typed", "blend", "more", "pair", "search")
    by_name = {m: {"name": m} for m in names}
    return dict(
        split="development",
        diagnostic_only=True,
        frozen_primary=None,
        seal="c" * 64,
        panel_sha256="b" * 64,
        references={},
        seeds=[36701, 36702],
        decision={
            "missing": [],
            "ranking": list(names),
            "scores": dict(by_name),
            "contrasts": [{"index": n} for n in range(15)],
        },
        diagnostics=dict(by_name, released={}),
        reports={
            "released": {},
            **{f"paper-v2-{m}-{s}": {"part": m + s} for m in names for s in "ab"},
        },
        checks=dict(by_name),
        metric_differences=dict(by_name),
        learning=dict(by_name),
        errors_sha256=hashlib.sha256(b"errors").hexdigest(),
    )


def test_study_round_trip_keeps_every_aggregate_once(
    study: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = example()
    sha = study.digest(study.canonical(raw))
    result = tmp_path / "study.json"
    result.write_bytes(study.canonical(raw))
    errors = tmp_path / "study.csv"
    errors.write_bytes(b"errors")
    folder = tmp_path / "database"
    confirm = Mock()
    monkeypatch.setattr(study.course_replay, "analyze", Mock(return_value={"result": "checked"}))
    monkeypatch.setattr(study.course_errors, "confirm", confirm)
    study.export(result, errors, folder, "c" * 64, sha)
    assert study.load(folder, "c" * 64, sha) == raw
    confirm.assert_called_with({"result": "checked"}, raw)
    for seal, key in [("c" * 64, "0" * 64), ("1" * 64, sha)]:
        with pytest.raises(ValueError, match="digest|seal"):
            study.load(folder, seal, key)
    (folder / "errors.csv").write_bytes(b"edited")
    with pytest.raises(ValueError, match="digest"):
        study.load(folder, "c" * 64, sha)
    (folder / "errors.csv").write_bytes(b"errors")
    (folder / "typed.json").write_text("{}")
    with pytest.raises(ValueError, match="digest|part"):
        study.load(folder, "c" * 64, sha)


def test_partial_or_different_study_cannot_be_presented_as_the_full_cohort(
    study: ModuleType,
) -> None:
    raw = example()
    for change in (
        {"split": "protected"},
        {"frozen_primary": 0.1},
        {"seeds": [36701]},
        {"diagnostic_only": False},
        {"decision": dict(raw["decision"], missing=["search"])},
        {"decision": dict(raw["decision"], contrasts=[{"index": i} for i in range(14)])},
        {"rows": ["private data"]},
    ):
        with pytest.raises(ValueError, match="study|cohort"):
            study.check(dict(raw, **change), "c" * 64)
