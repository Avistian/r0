"""Resume the extra pass only at the verified initial weights or a later saved boundary."""

import hashlib
import json
import sys
from importlib import import_module
from pathlib import Path
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts"))
resume = import_module("mixture367.reference_resume")
guard = import_module("mixture367.reference_reservation")
launch = import_module("mixture367.modal_reference")


def test_context_restart_rejects_a_different_initial_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base = tmp_path / "interrupted"
    base.mkdir()
    spec = launch.spec("v2-context-varied-b")
    (base / "audit.json").write_text(json.dumps(dict(spec=spec)))
    (base / "schedule.json").write_text("{}")
    (base / "metrics.jsonl").write_text('{"step":0}\n')
    (base / "checkpoint.pt").write_bytes(b"fixture")
    files = {f.name: resume.digest(f) for f in base.iterdir()}
    (base / "manifest.json").write_text(json.dumps(files))
    record = dict(spec=spec, audit_sha256=files["audit.json"], revision="r")
    (tmp_path / "submission.json").write_text(json.dumps(record))
    (tmp_path / "app.json").write_text(json.dumps({"revision": "r"}))
    (tmp_path / "call.json").write_text(json.dumps({"call_id": "fc-verified"}))
    check = Mock(return_value=spec["initial_fingerprint"])
    monkeypatch.setattr(resume, "check_state", check)
    assert guard.initial_restart(tmp_path, record)
    check.return_value = launch.spec("v2-context-varied-a")["initial_fingerprint"]
    assert not guard.initial_restart(tmp_path, record)


def test_context_resume_preserves_the_original_history() -> None:
    spec = launch.spec("v2-context-fixed-a")
    initial = spec["initial_fingerprint"]
    events = [dict(step=0, initial_fingerprint=initial), dict(step=250), dict(step=500)]
    prefix = "".join(json.dumps(x) + "\n" for x in events[:2])
    prior = dict(step=250, files={"metrics.jsonl": hashlib.sha256(prefix.encode()).hexdigest()})
    audit = dict(spec=spec, continuation=prior)
    resume.check_context_history(audit, events, "new")
    resume.check_context_history(dict(spec=spec), events[:1], initial)
    with pytest.raises(ValueError, match="initial"):
        resume.check_context_history(dict(spec=spec), events[:1], "different")
    for edited in (
        [dict(step=0), *events[1:]],
        [events[0], dict(step=250, changed=True), events[2]],
        [events[0], events[2]],
        [*events, dict(step=600)],
    ):
        with pytest.raises(ValueError, match="context"):
            resume.check_context_history(audit, edited, "new")


def test_unsegmented_context_resume_cannot_roll_back_or_change_a_retained_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "interrupted"
    root.mkdir()
    spec = launch.spec("v2-context-fixed-a")
    (root / "metrics.jsonl").write_bytes(b'{"step":500}\n')
    (root / "checkpoint.pt").write_bytes(b"same")
    (root / "schedule.json").write_bytes(b"schedule")
    files = {p.name: resume.digest(p) for p in root.iterdir()}
    previous = dict(step=500, files=files, revision="r", fingerprint="same", evidence_key="a" * 32)
    audit = dict(spec=spec, continuation=previous, schedule_sha256=files["schedule.json"])
    (root / "audit.json").write_text(json.dumps(audit))
    source = dict(
        app="r0-367-tabicl-probe",
        environment="r0-367",
        evidence_volume="r0-367-evidence",
        evidence_key="b" * 32,
        revision="r",
        mode="EXECUTE_REQUESTED",
        probe=True,
        diagnostic_only=True,
        modeled_usd="1.98519224",
        audit_sha256=resume.digest(root / "audit.json"),
        **audit,
    )
    ledger = tmp_path / "ledger"
    ledger.write_text(json.dumps(source) + "\n")
    (tmp_path / "app.json").write_text(json.dumps({"revision": "r"}))
    (tmp_path / "call.json").write_text(json.dumps({"call_id": "fc-verified"}))
    (tmp_path / "submission.json").write_text(json.dumps(source))

    def publish() -> None:
        hashes = {p.name: resume.digest(p) for p in root.iterdir() if p.name != "manifest.json"}
        (root / "manifest.json").write_text(json.dumps(hashes))

    publish()
    verify = Mock(return_value="same")
    monkeypatch.setattr(resume, "check_state", verify)
    result = resume.prepare(tmp_path, ledger, spec)
    assert result["continuation"]["files"] == files
    verify.return_value = "other"
    with pytest.raises(ValueError, match="retained"):
        resume.prepare(tmp_path, ledger, spec)
    verify.return_value = "same"
    (root / "checkpoint.pt").write_bytes(b"swapped")
    publish()
    with pytest.raises(ValueError, match="retained"):
        resume.prepare(tmp_path, ledger, spec)
    for step in (250, 501, 2500):
        (root / "metrics.jsonl").write_text(json.dumps(dict(step=step)) + "\n")
        publish()
        with pytest.raises(ValueError, match="progress"):
            resume.prepare(tmp_path, ledger, spec)
    (root / "metrics.jsonl").write_bytes(b'{"step":750}\n')
    publish()
    assert resume.prepare(tmp_path, ledger, spec)["continuation"]["step"] == 750
    pause = dict(start_step=500, stop_step=750, seconds=220, staging_seconds=21, peak_gib=10)
    (root / "pause.json").write_text(json.dumps(pause))
    publish()
    result = resume.prepare(tmp_path, ledger, spec)
    assert "pause.json" not in result["continuation"]["files"]
    (root / "pause.json").write_text(json.dumps(dict(pause, stop_step=1000)))
    with pytest.raises(ValueError, match="pause"):
        resume.prepare(tmp_path, ledger, spec)
    publish()
    with pytest.raises(ValueError, match="pause"):
        resume.prepare(tmp_path, ledger, spec)
