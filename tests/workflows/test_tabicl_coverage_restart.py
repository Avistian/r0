"""Local verification for coverage_restart."""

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
    return import_module("coverage_restart")


def candidate(study: ModuleType, i: int, n: int, *, success: bool = False) -> dict[str, object]:
    from dataclasses import asdict

    req = study.policy.request(i, n)
    row: dict[str, object] = {
        "request": asdict(req),
        "reason": "accepted" if success else "rejected",
    }
    if success:
        row.update(identity=f"slot{i}", sha256=study.sha(b"table"))
    return row


def test_keep_completed_slots_and_replay_last_incomplete_slot(
    study: ModuleType, tmp_path: Path
) -> None:
    import json

    a, b = study.coverage_rare.positions(9600, 9984)[:2]
    records = [
        candidate(study, a, 0),
        candidate(study, a, 1, success=True),
        candidate(study, b, 0),
    ]
    source = tmp_path / "source"
    source.mkdir()
    target = tmp_path / "target"
    target.mkdir()
    (source / f"slot{a}.npz").write_bytes(b"table")
    document = b"".join(study.line(row) for row in records)
    assert [json.loads(x)["reason"] for x in document.splitlines()] == [
        "rejected",
        "accepted",
        "rejected",
    ]
    keep, retry = study.recover(source, target, document, [a, b])
    assert keep == 1
    assert retry == study.line(records[-1])
    assert (target / f"slot{a}.npz").read_bytes() == b"table"
    assert (source / f"slot{a}.npz").read_bytes() == b"table"


@pytest.mark.parametrize("case", ["missing", "extra", "modified", "path", "truncated"])
def test_restart_refuses_damaged_history(study: ModuleType, tmp_path: Path, case: str) -> None:
    a, b = study.coverage_rare.positions(9600, 9984)[:2]
    record = candidate(study, b if case == "missing" else a, 0, success=True)
    if case == "path":
        record["identity"] = "../slot"
    content = study.line(record)
    if case == "extra":
        content += study.line(candidate(study, a, 1))
    if case == "truncated":
        content = content[:-1]
    (tmp_path / f"slot{a}.npz").write_bytes(b"changed" if case == "modified" else b"table")
    (tmp_path / "new").mkdir()
    with pytest.raises(ValueError, match="proposal|payload|slot|ledger"):
        study.recover(tmp_path, tmp_path / "new", content, [a, b])
