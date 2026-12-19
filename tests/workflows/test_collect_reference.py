"""Recover the files of an already reserved transformer call, without another submission."""

import hashlib
import json
import sys
from importlib import import_module
from pathlib import Path
from unittest.mock import MagicMock

import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts"))


def fixture(root: Path, modal: MagicMock) -> tuple[Path, Path, dict[str, bytes]]:
    probe = import_module("mixture367.modal_reference")
    run = root / "reserved"
    run.mkdir()
    schedule = b'{"publications":{}}'
    spec = probe.spec("v2-10000-b")
    audit = dict(
        spec=spec,
        schedule=json.loads(schedule),
        schedule_sha256=hashlib.sha256(schedule).hexdigest(),
    )
    plan, raw = probe.plan_run(audit, "b" * 40, True)
    record = dict(
        plan, evidence_key="c" * 32, spent_usd="0", reserved_total_usd=plan["modeled_usd"]
    )
    ledger = root / "ledger.jsonl"
    ledger.write_text(json.dumps(record) + "\n")
    (run / "submission.json").write_text(json.dumps(record))
    (run / "app.json").write_text(json.dumps(dict(app_id="ap-test", revision="b" * 40)))
    (run / "call.json").write_text(json.dumps(dict(call_id="fc-test")))
    files = {
        "audit.json": raw,
        "schedule.json": schedule,
        "metrics.jsonl": b"events",
        "checkpoint.pt": b"checkpoint",
        "measurement.json": b"measurement",
        "classification.npz": b"classifier",
        "regression.npz": b"regressor",
    }
    modal.exception.ConnectionError = ConnectionError
    modal.FunctionCall.from_id.return_value.get.return_value = {
        name: hashlib.sha256(data).hexdigest() for name, data in files.items()
    }

    def chunks(name: str) -> list[bytes]:
        assert name.startswith("c" * 32 + "/")
        return [files[name.split("/")[-1]]]

    modal.Volume.from_name.return_value.read_file.side_effect = chunks
    return run, ledger, files


def test_collect_reuses_one_call_and_continues_a_partial_download(tmp_path: Path) -> None:
    collector = import_module("mixture367.collect_reference")
    modal = MagicMock()
    run, ledger, files = fixture(tmp_path, modal)
    (run / "audit.json").write_bytes(files["audit.json"])
    collector.collect(modal, run, ledger)
    modal.FunctionCall.from_id.assert_called_once_with("fc-test")
    modal.App.assert_not_called()
    modal.Volume.from_name.assert_called_once_with("r0-367-evidence", environment_name="r0-367")
    reader = modal.Volume.from_name.return_value.read_file
    assert reader.call_count == len(files) - 1
    assert all((run / k).read_bytes() == v for k, v in files.items())
    collector.collect(modal, run, ledger)
    assert reader.call_count == len(files) - 1
    assert len(ledger.read_text().splitlines()) == 1


@pytest.mark.parametrize("change", ["ledger", "revision", "call", "key", "scope", "cost"])
def test_collect_rejects_unlinked_reservations_before_lookup(tmp_path: Path, change: str) -> None:
    collector = import_module("mixture367.collect_reference")
    modal = MagicMock()
    run, ledger, _ = fixture(tmp_path, modal)
    if change == "ledger":
        ledger.write_text("")
    elif change == "revision":
        (run / "app.json").write_text(json.dumps(dict(app_id="ap-test", revision="a" * 40)))
    elif change == "call":
        (run / "call.json").write_text(json.dumps(dict(call_id="bad")))
    else:
        row = json.loads(ledger.read_text())
        if change == "key":
            row["evidence_key"] = "../other"
        elif change == "scope":
            row["evidence_volume"] = "other"
        else:
            row["modeled_usd"] = "2"
        ledger.write_text(json.dumps(row) + "\n")
        (run / "submission.json").write_text(json.dumps(row))
    with pytest.raises(ValueError, match="reservation"):
        collector.collect(modal, run, ledger)
    modal.FunctionCall.from_id.assert_not_called()
    modal.Volume.from_name.assert_not_called()


@pytest.mark.parametrize("change", ["path", "data", "local", "schedule", "incomplete"])
def test_collect_checks_manifest_and_local_artifacts(tmp_path: Path, change: str) -> None:
    collector = import_module("mixture367.collect_reference")
    modal = MagicMock()
    run, ledger, files = fixture(tmp_path, modal)
    manifest = modal.FunctionCall.from_id.return_value.get.return_value
    if change == "path":
        manifest["../private"] = manifest["audit.json"]
    elif change == "data":
        files["regression.npz"] = b"corrupt"
    elif change == "local":
        (run / "checkpoint.pt").write_bytes(b"corrupt")
    elif change == "schedule":
        manifest["schedule.json"] = "e" * 64
    else:
        del manifest["regression.npz"]
    with pytest.raises(ValueError, match="evidence"):
        collector.collect(modal, run, ledger)
    assert not (tmp_path / "private").exists()


def test_interrupted_call_recovers_only_the_retained_checkpoint(tmp_path: Path) -> None:
    collector = import_module("mixture367.collect_reference")
    modal = MagicMock()
    run, ledger, _ = fixture(tmp_path, modal)
    manifest = modal.FunctionCall.from_id.return_value.get.return_value
    for name in ("measurement.json", "classification.npz", "regression.npz"):
        del manifest[name]
    with pytest.raises(InterruptedError, match="checkpoint"):
        collector.collect(modal, run, ledger)
    assert (run / "interrupted" / "checkpoint.pt").read_bytes() == b"checkpoint"
    assert not (run / "measurement.json").exists()


@pytest.mark.parametrize("step", [0, 500])
def test_recovery_guidance_depends_on_actual_checkpoint(tmp_path: Path, step: int) -> None:
    collector = import_module("mixture367.collect_reference")
    modal = MagicMock()
    run, ledger, files = fixture(tmp_path, modal)
    manifest = modal.FunctionCall.from_id.return_value.get.return_value
    for name in ("measurement.json", "classification.npz", "regression.npz"):
        del manifest[name]
    files["metrics.jsonl"] = json.dumps(dict(step=step)).encode() + b"\n"
    manifest["metrics.jsonl"] = hashlib.sha256(files["metrics.jsonl"]).hexdigest()
    with pytest.raises(InterruptedError, match="checkpoint") as caught:
        collector.collect(modal, run, ledger)
    message = str(caught.value)
    assert ("--continue-from" in message) == bool(step)
    assert ("--pool" in message) == (step == 0)
