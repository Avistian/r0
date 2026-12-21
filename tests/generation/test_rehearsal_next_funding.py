"""Semantically separate diagnostics still debit the existing $75 reservation file."""

import hashlib
import json
import sys
from decimal import Decimal
from importlib import import_module
from pathlib import Path
from typing import Any

import pytest


@pytest.fixture
def funding(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    module = import_module("rehearsal.next_run.funding")
    monkeypatch.setattr(module.budget, "SEALED", {})
    return module


def setup_control(
    funding: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, str]:
    name = "end-control"
    p = dict(job=name, stage="C", cores=64, timeout=3600, cursor=0, tables=2400)
    row = funding.budget.reserve(tmp_path, p)
    ledger = tmp_path / funding.budget.LEDGER
    sha = hashlib.sha256(ledger.read_bytes()).hexdigest()
    monkeypatch.setattr(funding, "CONTROL", sha)
    folder = tmp_path / name
    folder.mkdir()
    (folder / "reservation.json").write_text(json.dumps(row))
    return ledger, sha


def probe(funding: Any, digest: str, i: int = 1) -> dict[str, Any]:
    return dict(
        job=f"check-qualify-{i:02d}",
        archive="a" * 64,
        revision="b" * 40,
        control=digest,
        **funding.policy.spec("qualify"),
    )


def test_diagnostics_wait_for_a_finished_control_and_keep_a_verifiable_prefix(
    funding: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger, sha = setup_control(funding, tmp_path, monkeypatch)
    prefix = ledger.read_bytes()
    packet = probe(funding, sha)
    with pytest.raises(ValueError, match="control"):
        funding.reserve(tmp_path, tmp_path, packet)
    assert ledger.read_bytes() == prefix
    (tmp_path / "end-control/result.json").write_text('{"exit_code": 0}')
    row = funding.reserve(tmp_path, tmp_path, packet)
    prior = Decimal(json.loads(prefix)["usd"])
    assert Decimal(row["reserved_usd"]) == prior + Decimal(row["usd"])
    assert ledger.read_bytes().startswith(prefix)
    assert len(ledger.read_text().splitlines()) == 2
    assert funding.control_bytes(ledger.read_bytes()) == prefix
    with pytest.raises(ValueError, match="duplicate"):
        funding.reserve(tmp_path, tmp_path, packet)
    with pytest.raises(ValueError, match="control"):
        funding.reserve(tmp_path, tmp_path, dict(probe(funding, sha, 2), control="8" * 64))
    with pytest.raises(ValueError, match="control"):
        funding.control_bytes(ledger.read_bytes()[len(prefix) :])


def test_failure_never_frees_a_reservation(
    funding: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger, sha = setup_control(funding, tmp_path, monkeypatch)
    path = tmp_path / "end-control/result.json"
    path.write_text('{"exit_code": 1}')
    with pytest.raises(ValueError, match="control"):
        funding.reserve(tmp_path, tmp_path, probe(funding, sha))
    path.write_text('{"exit_code": 0}')
    row = funding.reserve(tmp_path, tmp_path, probe(funding, sha))
    monkeypatch.setattr(funding.budget, "LIMIT", Decimal(row["reserved_usd"]))
    with pytest.raises(ValueError, match="cap"):
        funding.reserve(tmp_path, tmp_path, probe(funding, sha, 2))
    assert len(ledger.read_text().splitlines()) == 2


def test_control_report_reuses_the_original_prefix_and_accounts_for_all_checks(
    funding: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ledger, sha = setup_control(funding, tmp_path, monkeypatch)
    prefix = ledger.read_bytes()
    (tmp_path / "end-control/result.json").write_text('{"exit_code": 0}')
    assert funding.history(prefix) == (prefix, {})
    row = funding.reserve(tmp_path, tmp_path, probe(funding, sha))
    full = ledger.read_bytes()
    assert funding.history(full) == (prefix, {row["packet"]["job"]: row})
    delivery = import_module("rehearsal.delivery")
    assert delivery.training_log(tmp_path) == prefix
    tampered = prefix + json.dumps(dict(row, usd="0")).encode() + b"\n"
    for content in (tampered, full[:-1], full + full[len(prefix) :], full + prefix):
        ledger.write_bytes(content)
        with pytest.raises(ValueError, match="history|control"):
            delivery.training_log(tmp_path)
    ledger.write_bytes(prefix)
    assert delivery.training_log(tmp_path) == prefix
