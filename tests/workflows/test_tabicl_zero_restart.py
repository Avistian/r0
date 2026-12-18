"""Local verification for scale_learning."""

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
    return import_module("scale_learning")


def test_initial_refusal_then_step_zero_remain_in_the_charged_history(
    study: ModuleType, tmp_path: Path
) -> None:
    import json

    plan = dict(
        audit_sha256="hash",
        revision="rev",
        segment={"start_step": 0},
        modeled_usd="1.98",
        context_repeat=True,
    )
    rejected, empty, launched = [dict(plan, evidence_key=k) for k in ("refusal", "zero", "ok")]
    entries = [rejected, empty, launched]
    path = tmp_path / "no-call-first"
    path.mkdir()
    (path / "submission.json").write_text(json.dumps(rejected))
    (path / "app.json").write_text(json.dumps(dict(revision="rev", app_id="ap-test")))
    (path / "submit.log").write_text(
        "ap-test\ncall = run.spawn(\nConflictError: The app is stopped or disabled"
    )
    run = tmp_path / "initial"
    run.mkdir()
    seen = {"zero"}
    assert study.failed_submissions(run, entries, plan, seen, initial_only=True) == [
        dict(start=0, modeled_usd="1.98")
    ]
    assert seen == {"zero", "refusal"}
    seen.add("ok")
    assert not study.failed_submissions(run / "continuation", entries, plan, seen)
    with pytest.raises(ValueError, match="unaccounted"):
        study.failed_submissions(run / "continuation", entries, plan, {"zero", "ok"})
    with pytest.raises(ValueError, match="unaccounted"):
        study.failed_submissions(run / "continuation", [], plan, seen)


def test_only_verified_initial_state_can_justify_a_fresh_restart(
    study: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json
    from unittest.mock import Mock

    root = tmp_path / "interrupted"
    root.mkdir()
    raw = b"input"
    manifest: dict[str, str] = {}
    files = ("checkpoint.pt", "audit.json", "metrics.jsonl", "schedule.json")
    for filename in files:
        p = root / filename
        p.write_bytes(raw)
        manifest[filename] = study.reference_resume.digest(p)
    (root / "manifest.json").write_text(json.dumps(manifest))
    (tmp_path / "call.json").write_text(json.dumps({"call_id": "fc-123"}))
    verify = Mock(return_value="initial")
    monkeypatch.setattr(study.reference_resume, "check_state", verify)
    study.zero_restart(root, {}, raw, "initial")
    verify.assert_called_once_with(root, {}, 0)
    with pytest.raises(ValueError, match="initial"):
        study.zero_restart(root, {}, raw, "other")
    local = "b4b592393c562e9637f4f810c45be882bece8f1fbcf5f07b0260d72d1cbc9f30"
    saved = "55b0fdb1ec07ce529f2c64be59bf837c711eee8d868786c79c5c744cc4852a94"
    verify.return_value = saved
    audit = {"spec": {"seed": 36702}}
    assert study.zero_restart(root, audit, raw, local) == saved
    with pytest.raises(ValueError, match="initial"):
        study.zero_restart(root, {"spec": {"seed": 36701}}, raw, local)
    with pytest.raises(ValueError, match="initial"):
        study.zero_restart(root, audit, raw, "0" + local[1:])
    verify.return_value = "0" + saved[1:]
    with pytest.raises(ValueError, match="initial"):
        study.zero_restart(root, audit, raw, local)
    verify.return_value = "initial"
    with pytest.raises(ValueError, match="initial"):
        study.zero_restart(root, {"continuation": {}}, raw, "initial")
    (root / "checkpoint.pt").write_bytes(b"edited")
    with pytest.raises(ValueError, match="initial"):
        study.zero_restart(root, {}, raw, "initial")


def test_zero_restart_requires_unused_optimizer_and_no_prior_stage(study: ModuleType) -> None:
    from unittest.mock import Mock

    original: dict[str, object] = {"muon": {"state": {}, "lr": 0.0003}}
    optimizer = Mock()
    optimizer.state_dict.return_value = original
    state: dict[str, object] = {"optimizer": original, "extensions": []}
    study.reference_resume.restore_optimizer(optimizer, state, 0)
    optimizer.load_state_dict.assert_called_once_with(original)
    used: dict[str, object] = {
        "optimizer": {"muon": {"state": {"n": 1}, "lr": 0.0003}},
        "extensions": [],
    }
    for bad in [used, dict(state, extensions=[1]), {"optimizer": original}]:
        with pytest.raises(ValueError, match="initial"):
            study.reference_resume.restore_optimizer(optimizer, bad, 0)
    study.reference_resume.restore_optimizer(optimizer, used, 500)
    optimizer.load_state_dict.assert_called_with(used["optimizer"])


def test_preemption_before_another_checkpoint_preserves_every_parent_byte(
    study: ModuleType, tmp_path: Path
) -> None:
    import json

    parent = dict(
        step=5000, fingerprint="exact", files={"checkpoint.pt": "a", "metrics.jsonl": "b"}
    )
    (tmp_path / "call.json").write_text(json.dumps({"call_id": "fc-123"}))
    child = dict(parent, evidence_key="new", audit_sha256="changed")
    events = [{"step": 0}, {"step": 5000}]
    study.check_retained(tmp_path, events, list(events), parent, child)
    for changed in (
        dict(child, step=5500),
        dict(child, fingerprint="other"),
        dict(child, files={"checkpoint.pt": "other", "metrics.jsonl": "b"}),
    ):
        with pytest.raises(ValueError, match="retained"):
            study.check_retained(tmp_path, events, events, parent, changed)
    with pytest.raises(ValueError, match="retained"):
        study.check_retained(tmp_path, events, events[:1], parent, child)
    (tmp_path / "call.json").write_text(json.dumps({"call_id": ""}))
    with pytest.raises(ValueError, match="retained"):
        study.check_retained(tmp_path, events, events, parent, child)
