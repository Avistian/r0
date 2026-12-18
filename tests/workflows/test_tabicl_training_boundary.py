"""An unfinished remote export must leave a resumable pre-boundary state."""

import hashlib
import json
import sys
from importlib import import_module
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts"))
journal = import_module("mixture367.training_attempt")
resume = import_module("mixture367.reference_resume")
small = import_module("mixture367.context_predict")


def stage(run: Path) -> None:
    run.mkdir()
    history = [dict(step=0), dict(step=4500)]
    journal.save(run / "checkpoint.pt", dict(history=history, step=4500))
    journal.save(
        run / "checkpoint.pt",
        dict(history=[*history, dict(step=5000)], step=5000, fingerprint="final"),
        defer=True,
    )


def test_an_interrupted_export_keeps_the_last_training_checkpoint(tmp_path: Path) -> None:
    run = tmp_path / "run"
    stage(run)
    report = dict(steps=5000, fingerprint="final", spec=dict(separate_tasks=True))
    (run / "classification.npz").write_bytes(b"first")
    with pytest.raises(ValueError, match="export"):
        journal.complete(run, report)
    journal.recover(run)
    assert torch.load(run / "checkpoint.pt", weights_only=True)["step"] == 4500
    assert [
        json.loads(row)["step"] for row in (run / "metrics.jsonl").read_text().splitlines()
    ] == [
        0,
        4500,
    ]
    assert not (run / "measurement.json").exists()
    (run / "regression.npz").write_bytes(b"second")
    for bad in (dict(report, steps=4999), dict(report, fingerprint="other")):
        with pytest.raises(ValueError, match="boundary"):
            journal.complete(run, bad)


def test_interrupted_final_install_restores_the_corresponding_measurement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = tmp_path / "run"
    stage(run)
    (run / "inference.npz").write_bytes(b"model")
    report = dict(steps=5000, fingerprint="final", spec={})
    with monkeypatch.context() as broken:
        broken.setattr(journal, "install", Mock(side_effect=TimeoutError))
        with pytest.raises(TimeoutError):
            journal.complete(run, report)
    journal.recover(run)
    assert torch.load(run / "checkpoint.pt", weights_only=True)["step"] == 5000
    assert json.loads((run / "measurement.json").read_bytes()) == report
    assert json.loads((run / "metrics.jsonl").read_text().splitlines()[-1])["step"] == 5000


def test_orphan_snapshot_does_not_change_resume_manifest(tmp_path: Path) -> None:
    raw = json.dumps(dict(spec=dict(snapshot_step=896))).encode()
    (tmp_path / "audit.json").write_bytes(raw)
    for name in ("schedule.json", "checkpoint.pt"):
        (tmp_path / name).write_bytes(b"history")
    directory = tmp_path / "step-896"
    directory.mkdir()
    for name in ("classification", "regression"):
        (directory / f"{name}.npz").write_bytes(b"staged")
    for step in (750, 896):
        (tmp_path / "metrics.jsonl").write_text(json.dumps(dict(step=step)) + "\n")
        manifest = resume.retained(tmp_path, raw)
        assert len(manifest) == (4 if step == 750 else 6)


def test_context_archive_is_published_only_after_a_complete_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "predictor.npz"
    net = small.ContextualLearner("joint", width=8)
    with monkeypatch.context() as broken:
        broken.setattr(small.np, "savez", Mock(side_effect=TimeoutError))
        with pytest.raises(TimeoutError):
            small.export(net, path)
        assert not path.exists()
    small.export(net, path)
    assert small.model.weight_fingerprint(small.restore(path)) == small.model.weight_fingerprint(
        net
    )
    with pytest.raises(FileExistsError):
        small.export(net, path)


def test_unproductive_continuation_can_only_return_the_exact_parent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = dict(segment_steps=5000, steps=10000)
    folder = tmp_path / "interrupted"
    folder.mkdir()
    for name in ("schedule.json", "checkpoint.pt"):
        (folder / name).write_bytes(b"unchanged")
    (folder / "metrics.jsonl").write_bytes(b'{"step":5000}\n')
    files = {p.name: resume.digest(p) for p in folder.iterdir()}
    parent = dict(
        step=5000, evidence_key="a" * 32, files=files, fingerprint="verified", revision="r"
    )
    audit = dict(spec=spec, continuation=parent, schedule_sha256="schedule")
    raw = json.dumps(audit).encode()
    (folder / "audit.json").write_bytes(raw)
    manifest = {p.name: resume.digest(p) for p in folder.iterdir()}
    submission = dict(
        app="r0-367-tabicl-probe",
        environment="r0-367",
        evidence_volume="r0-367-evidence",
        evidence_key="b" * 32,
        revision="r",
        mode="EXECUTE_REQUESTED",
        probe=True,
        diagnostic_only=True,
        modeled_usd="1.98",
        audit_sha256=hashlib.sha256(raw).hexdigest(),
        segment=resume.segment(spec, 5000),
        spec=spec,
        schedule_sha256="schedule",
        continuation=parent,
    )
    ledger = tmp_path / "ledger"
    ledger.write_text(json.dumps(submission) + "\n")
    (folder / "manifest.json").write_text(json.dumps(manifest))
    (tmp_path / "submission.json").write_text(json.dumps(submission))
    (tmp_path / "app.json").write_text(json.dumps(dict(revision="r")))
    (tmp_path / "call.json").write_text(json.dumps(dict(call_id="fc-parent")))
    check = Mock(return_value="verified")
    monkeypatch.setattr(resume, "check_state", check)
    result = resume.prepare(tmp_path, ledger, spec)
    check.assert_called_once()
    assert result["continuation"]["evidence_key"] == "b" * 32
    assert result["continuation"]["files"] == files
    check.return_value = "different"
    with pytest.raises(ValueError, match="retained"):
        resume.prepare(tmp_path, ledger, spec)
    check.return_value = "verified"
    (folder / "checkpoint.pt").write_bytes(b"altered")
    manifest["checkpoint.pt"] = resume.digest(folder / "checkpoint.pt")
    (folder / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="retained"):
        resume.prepare(tmp_path, ledger, spec)
