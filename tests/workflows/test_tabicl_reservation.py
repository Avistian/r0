"""Spend checks run on the locked ledger and before a typed archive can launch."""

import argparse
import json
import sys
from importlib import import_module
from pathlib import Path
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts"))
guard = import_module("mixture367.modal_probe")
provider = import_module("mixture367.probe_provider")
typed = import_module("mixture367.typed_remote")


def plan(key: str) -> dict[str, object]:
    return dict(
        app="r0-367-tabicl-probe",
        modeled_usd="1.98",
        diagnostic_only=True,
        revision="a" * 40,
        probe=True,
        evidence_key=key * 32,
        audit_sha256="b" * 64,
        continuation={"evidence_key": "c" * 32},
        cumulative_limit_usd=250,
    )


def test_one_child_per_parent_even_with_different_output_paths(tmp_path: Path) -> None:
    ledger = tmp_path / "ledger"
    guard.reserve(
        argparse.Namespace(out=tmp_path / "first", spent_usd="1"), plan("d"), ledger=ledger
    )
    before = ledger.read_bytes()
    args = argparse.Namespace(out=tmp_path / "second", spent_usd="1")
    with pytest.raises(ValueError, match="continuation"):
        guard.reserve(args, plan("e"), ledger=ledger)
    assert not args.out.exists()
    assert ledger.read_bytes() == before
    other = dict(plan("e"), continuation=dict(evidence_key="d" * 32))
    guard.reserve(args, other, ledger=ledger)
    assert len(ledger.read_bytes().splitlines()) == 2


def test_a_failed_spawn_is_not_an_outstanding_child(tmp_path: Path) -> None:
    ledger = tmp_path / "ledger"
    first = tmp_path / "no-call-1"
    guard.reserve(argparse.Namespace(out=first, spent_usd="1"), plan("d"), ledger=ledger)
    args = argparse.Namespace(out=tmp_path / "continuation", spent_usd="1")
    (first / "app.json").write_text(json.dumps(dict(app_id="ap-123", revision="a" * 40)))
    log = "ap-123\ncall = run.spawn(\nConflictError: The app is stopped or disabled"
    (first / "submit.log").write_text(log + "\nstage=result waiting")
    with pytest.raises(ValueError, match="continuation"):
        guard.reserve(args, plan("e"), ledger=ledger)
    (first / "submit.log").write_text(log)
    guard.reserve(args, plan("e"), ledger=ledger)
    assert len(ledger.read_bytes().splitlines()) == 2
    assert json.loads(ledger.read_bytes().splitlines()[-1])["reserved_total_usd"] == "4.96"


def test_first_repeat_requires_room_for_the_pair_without_billing_the_pair(tmp_path: Path) -> None:
    ledger = tmp_path / "ledger"
    args = argparse.Namespace(out=tmp_path / "start", spent_usd="238")
    first = plan("a")
    del first["continuation"]
    first.update(context_repeat=True, seed=36701, spec=dict(graph_index="e" * 64))
    with pytest.raises(ValueError, match="pair"):
        guard.reserve(args, first, ledger=ledger)
    assert not args.out.exists()
    assert not ledger.read_bytes()
    args.spent_usd = "210"
    guard.reserve(args, first, ledger=ledger)
    assert json.loads(ledger.read_bytes())["reserved_total_usd"] == "211.98"
    args.out = tmp_path / "duplicate"
    with pytest.raises(ValueError, match="repeat"):
        guard.reserve(args, dict(first, evidence_key="d" * 32), ledger=ledger)
    guard.reserve(args, dict(first, evidence_key="f" * 32, seed=36702), ledger=ledger)
    assert json.loads(ledger.read_bytes().splitlines()[-1])["reserved_total_usd"] == "213.96"


def test_changed_upload_is_rejected_before_billing_or_remote_access(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = tmp_path / "mutated.zip"
    src.write_bytes(b"changed")
    fixed = dict(archive="1" * 64, index="2" * 64, size=src.stat().st_size)
    monkeypatch.setattr(typed, "publication", Mock(return_value=fixed))
    module = Mock(side_effect=AssertionError("unexpected remote access"))
    monkeypatch.setattr(provider.importlib, "import_module", module)
    request = dict(
        plan("d"),
        spec=dict(graph_index=fixed["index"]),
        typed_archive_sha256=fixed["archive"],
        read_only={},
    )
    reserve = Mock()
    with pytest.raises(ValueError, match="digest"):
        provider.submit(request, b"raw", tmp_path, typed_archive=src, reserve=reserve)
    reserve.assert_not_called()
    module.assert_not_called()


@pytest.mark.parametrize("changed", [True, False])
def test_source_preparation_precedes_any_reservation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, changed: bool
) -> None:
    src = tmp_path / "upload.zip"
    src.write_bytes(b"fixture")
    request = dict(plan("d"), typed_archive_sha256="e" * 64)
    monkeypatch.setattr(typed, "prepare_upload", Mock(return_value=src))
    monkeypatch.setattr(
        provider.subprocess, "check_output", Mock(return_value=("f" if changed else "a") * 40)
    )
    archive = Mock(side_effect=OSError("cannot write source"))
    monkeypatch.setattr(provider.subprocess, "run", archive)
    reserve = Mock()
    submit = Mock()
    monkeypatch.setattr(provider, "_submit", submit)
    with pytest.raises(ValueError if changed else OSError, match="source"):
        provider.submit(request, b"raw", tmp_path, typed_archive=src, reserve=reserve)
    assert archive.call_count == int(not changed)
    reserve.assert_not_called()
    submit.assert_not_called()


def test_initial_repeat_can_recover_a_verified_refusal_only_once(tmp_path: Path) -> None:
    ledger = tmp_path / "ledger"
    refused = tmp_path / "no-call-1"
    record = plan("a")
    del record["continuation"]
    record.update(context_repeat=True, seed=36701, spec=dict(graph_index="e" * 64))
    guard.reserve(argparse.Namespace(out=refused, spent_usd="210"), record, ledger=ledger)
    (refused / "app.json").write_text(json.dumps(dict(app_id="ap-123", revision="a" * 40)))
    args = argparse.Namespace(out=tmp_path / "evidence", spent_usd="210")
    again = dict(record, evidence_key="d" * 32)
    notice = "ap-123\ncall = run.spawn(\nConflictError: The app is stopped or disabled"
    (refused / "submit.log").write_text(notice)
    call = refused / "call.json"
    call.write_text('{"call_id":"fc-existing"}')
    with pytest.raises(ValueError, match="repeat"):
        guard.reserve(args, again, ledger=ledger)
    call.unlink()
    with pytest.raises(ValueError, match="repeat"):
        guard.reserve(args, dict(again, audit_sha256="c" * 64), ledger=ledger)
    guard.reserve(args, again, ledger=ledger)
    args.out = tmp_path / "duplicate"
    with pytest.raises(ValueError, match="repeat"):
        guard.reserve(args, dict(again, evidence_key="e" * 32), ledger=ledger)
    lines = ledger.read_bytes().splitlines()
    assert len(lines) == 2
    assert json.loads(lines[-1])["reserved_total_usd"] == "213.96"


def test_a_verified_private_upload_is_reserved_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hashlib

    src = tmp_path / "source"
    src.write_bytes(b"verified")
    fixed = dict(
        archive=hashlib.sha256(src.read_bytes()).hexdigest(),
        index="2" * 64,
        size=src.stat().st_size,
    )
    monkeypatch.setattr(typed, "publication", Mock(return_value=fixed))
    reserve = Mock(side_effect=lambda: src.write_bytes(b"changed"))

    def submit(
        request: object, raw: bytes, out: Path, *, scratch: Path, typed_archive: Path
    ) -> None:
        assert typed_archive.parent == scratch
        assert (scratch / "source.tar").stat().st_size > 0
        reserve.assert_called_once_with()
        assert typed_archive.read_bytes() == b"verified"
        assert not typed_archive.samefile(src)

    monkeypatch.setattr(provider, "_submit", submit)
    request = dict(
        plan("d"),
        revision=provider.subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=provider.ROOT, text=True
        ).strip(),
        spec=dict(graph_index=fixed["index"]),
        typed_archive_sha256=fixed["archive"],
        read_only={},
    )
    provider.submit(request, b"raw", tmp_path, typed_archive=src, reserve=reserve)
    assert src.read_bytes() == b"changed"
