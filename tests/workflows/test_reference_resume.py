"""An interrupted transformer probe keeps its evidence and cannot replay spent updates."""

import hashlib
import json
import sys
from importlib import import_module
from pathlib import Path
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts"))
probe = import_module("mixture367.modal_reference")
continuation = import_module("mixture367.reference_resume")


@pytest.mark.parametrize("letter", ["a", "b"])
@pytest.mark.parametrize(
    ("name", "shares"),
    [
        ("native45", "native=9,history=5,nine-wide=5,equal-weight"),
        ("history-nine", "history,nine-wide"),
    ],
)
def test_mixture_screen_changes_only_the_source_shares(name: str, shares: str, letter: str) -> None:
    config = probe.spec(f"v2-{name}-{letter}")
    baseline = probe.spec(f"v2-10000-{letter}")
    assert config == dict(baseline, mixture=shares)
    audit = dict(spec=config, schedule={"publications": {}}, schedule_sha256="hash")
    plan, _ = probe.plan_run(audit, "rev", False)
    assert plan["segment"] == dict(start_step=0, end_step=2500, total_steps=10000)
    assert plan["seconds"] == 1800
    assert 0 < float(plan["modeled_usd"]) < 2
    with pytest.raises(ValueError, match="settings"):
        probe.plan_run(
            dict(audit, spec=dict(config, mixture="native=2,history,nine-wide")), "rev", False
        )


@pytest.mark.parametrize("letter", ["a", "b"])
def test_each_disjoint_training_segment_needs_a_separate_bounded_reservation(letter: str) -> None:
    config = probe.spec(f"v2-10000-{letter}")
    base = probe.spec(f"v2-2500-{letter}")
    base.pop("snapshot_step")
    assert config == dict(
        base,
        steps=10000,
        interval=500,
        segment_steps=2500,
        support_screen="windows-v1",
        table_batch_columns=256,
    )
    audit = dict(spec=config, schedule={"publications": {}}, schedule_sha256="hash")
    for start, end in [(0, 2500), (1500, 2500), (2500, 5000), (5000, 7500), (7500, 10000)]:
        if start:
            audit["continuation"] = {"step": start, "revision": "rev"}
        plan, raw = probe.plan_run(audit, "rev", False)
        assert json.loads(raw) == audit
        assert plan["segment"] == dict(start_step=start, end_step=end, total_steps=10000)
        assert plan["updates"] == end - start
        assert plan["seconds"] == 1800
        assert 0 < float(plan["modeled_usd"]) < 2
    for bad in (-1, 10000, 10001, True):
        with pytest.raises(ValueError, match="segment"):
            probe.plan_run(dict(audit, continuation=dict(step=bad)), "rev", False)
    with pytest.raises(ValueError, match="settings"):
        probe.plan_run(dict(audit, spec=dict(config, segment_steps=10000)), "rev", False)


@pytest.mark.parametrize("paid", [False, True])
@pytest.mark.parametrize("previous", ["a" * 40, None])
def test_segment_refuses_revision_drift_before_billing(paid: bool, previous: str | None) -> None:
    parent = {"step": 1500, "revision": previous}
    audit = dict(
        spec=probe.spec("v2-10000-b"),
        schedule={"publications": {}},
        schedule_sha256="hash",
        continuation=parent,
    )
    with pytest.raises(ValueError, match="revision"):
        probe.plan_run(audit, "b" * 40, paid)


def test_interrupted_boundary_cannot_consume_the_next_reservation() -> None:
    config = probe.spec("v2-10000-a")
    span = continuation.segment(config, 1500)
    continuation.check_progress(config, span, 2000, False)
    continuation.check_progress(config, span, 2500, True)
    for step, planned in ((1500, False), (2500, False), (3000, False), (2000, True)):
        with pytest.raises(ValueError, match="segment"):
            continuation.check_progress(config, span, step, planned)


def test_resubmitted_container_preserves_partial_checkpoint_and_refuses_other_input(
    tmp_path: Path,
) -> None:
    folder = tmp_path / "evidence"
    folder.mkdir()
    raw = b"original"
    (folder / "audit.json").write_bytes(raw)
    with pytest.raises(ValueError, match="checkpoint"):
        continuation.retained(folder, raw)
    for name in ("schedule.json", "metrics.jsonl", "checkpoint.pt"):
        (folder / name).write_bytes(b"saved")
    (folder / "checkpoint.tmp").write_bytes(b"partial")
    with pytest.raises(ValueError, match="audit"):
        continuation.retained(folder, b"other")
    saved = continuation.retained(folder, raw)
    assert set(saved) == {"audit.json", "schedule.json", "metrics.jsonl", "checkpoint.pt"}
    assert saved["checkpoint.pt"] == hashlib.sha256(b"saved").hexdigest()
    assert (folder / "audit.json").read_bytes() == raw


def test_recovery_only_stages_remaining_training_and_validation(tmp_path: Path) -> None:
    src = tmp_path / "source"
    for arm in probe.modal_probe.ARMS:
        path = src / arm / "pool"
        (path / "ready").mkdir(parents=True)
        for file in ("published.json", "selection.jsonl", "ready/schedule.json"):
            (path / file).write_bytes(b"fixture")
    rows = [
        dict(arm="native", identity=s * 64, sha256=hashlib.sha256(s.encode()).hexdigest())
        for s in "abc"
    ]
    for s in "bc":
        (src / "native/pool/ready" / (s * 64 + ".npz")).write_bytes(s.encode())
    plan = dict(training=rows[:2], validation=rows[2:], rejected=[rows[0]])
    probe.stage(src, tmp_path / "copy", plan, skip_tables=1)
    assert {p.stem for p in (tmp_path / "copy").rglob("*.npz")} == {"b" * 64, "c" * 64}


def test_recovery_is_a_new_paid_call_with_pinned_prior_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = probe.spec("v2-2500-b")
    recovery = dict(step=250, evidence_key="a" * 32, files={"checkpoint.pt": "d" * 64})
    audit = dict(
        spec=spec, schedule={"publications": {}}, schedule_sha256="schedule", continuation=recovery
    )
    monkeypatch.setattr(continuation, "prepare", Mock(return_value=audit))
    monkeypatch.setattr(probe, "personal_account", Mock())
    submit = Mock()
    monkeypatch.setattr(probe.probe_provider, "_submit", submit)
    ledger = tmp_path / "ledger"
    ledger.write_text('{"spent_usd":"62","modeled_usd":"2"}\n')
    args = [
        "--condition",
        "v2-2500-b",
        "--ledger",
        str(ledger),
        "--continue-from",
        str(tmp_path / "first"),
        "--execute-paid-run",
        "--personal-workspace",
        "test",
        "--spent-usd",
        "7",
        "--out",
        str(tmp_path / "second"),
    ]
    monkeypatch.setenv("I_APPROVED_PAID_RUN", "yes")
    with pytest.raises(ValueError, match="reservation"):
        probe.main(args)
    probe.main([*args, "--cumulative-limit-usd", "150"])
    submit.assert_called_once()
    record = json.loads((tmp_path / "second/submission.json").read_bytes())
    assert record["continuation"] == recovery
    assert record["updates"] == spec["steps"]
    assert record["evidence_key"] != recovery["evidence_key"]
    assert float(record["reserved_total_usd"]) > 65
    assert json.loads(submit.call_args.args[1]) == audit
