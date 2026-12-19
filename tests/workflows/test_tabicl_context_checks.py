"""All four local input checks must precede the first context reservation."""

import hashlib
import json
import sys
from importlib import import_module
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts"))
launch = import_module("mixture367.modal_reference")
check = import_module("mixture367.context_probe")


def test_context_proof_binds_every_ordered_row_and_label() -> None:
    from types import SimpleNamespace

    view = SimpleNamespace(
        classes=("blue", "red"),
        row_ids=("c", "a", "b", "q1", "q2"),
        context_count=3,
        context_targets=("red", "red", "blue"),
        query_ids=("q1", "q2"),
    )
    queries, support = hashlib.sha256(), hashlib.sha256()
    check.update_hashes(queries, support, "table", view, ("blue", "red"))
    assert (
        queries.digest()
        == hashlib.sha256(b'["table",["blue","red"],["q1","q2"],["blue","red"]]').digest()
    )
    assert (
        support.digest() == hashlib.sha256(b'["table",["c","a","b"],["red","red","blue"]]').digest()
    )


def test_only_current_four_dry_runs_are_sufficient_before_spending(tmp_path: Path) -> None:
    reports: dict[str, dict[str, Any]] = {}
    for name in launch.context_training.CONDITIONS:
        spec = launch.spec(name)
        pin = launch.context_training.PINS[spec["seed"]]
        policy = spec["context_policy"]
        reports[name] = dict(
            mode="DRY_RUN",
            seed=spec["seed"],
            revision="d" * 40,
            spec=spec,
            schedule_sha256=pin[policy],
            query_sha256=pin["queries"],
            support_sha256=pin[policy + "_support"],
            audit_sha256=launch.context_training.AUDITS[name],
            context_parent=dict(
                evidence_key=("a" if spec["seed"] == 36701 else "b") * 32,
                audit_sha256="e" * 64,
                schedule_sha256=pin["schedule"],
                revision=check.REVISION,
            ),
            typed_archive_sha256="f" * 64,
        )
    selected = "v2-context-fixed-a"
    plan = dict(reports[selected], mode="EXECUTE_REQUESTED")
    for name, row in reports.items():
        with pytest.raises(ValueError, match="missing"):
            check.paired_dry_runs(tmp_path, plan, launch.spec)
        (tmp_path / (name + ".json")).write_text(json.dumps(row))
    expected = {name: row["audit_sha256"] for name, row in reports.items()}
    assert check.paired_dry_runs(tmp_path, plan, launch.spec) == expected
    resume = dict(plan, audit_sha256="8" * 64, continuation={"step": 250})
    assert check.paired_dry_runs(tmp_path, resume, launch.spec) == expected
    with pytest.raises(ValueError, match="dry run"):
        check.paired_dry_runs(tmp_path, dict(plan, audit_sha256="8" * 64), launch.spec)
    last = "v2-context-varied-b"
    repaired = reports[last]
    for wrong in (
        dict(audit_sha256="7" + repaired["audit_sha256"][1:]),
        dict(query_sha256="0" * 64),
        dict(support_sha256="0" * 64),
        dict(schedule_sha256="0" * 64),
        dict(mode="EXECUTE_REQUESTED"),
        dict(revision="3" * 40),
        dict(spec=reports[selected]["spec"]),
        dict(typed_archive_sha256="9" * 64),
        dict(continuation={"step": 500}),
        dict(context_parent=dict(repaired["context_parent"], evidence_key="f" * 32)),
    ):
        (tmp_path / (last + ".json")).write_text(json.dumps(dict(repaired, **wrong)))
        with pytest.raises(ValueError, match="dry run"):
            check.paired_dry_runs(tmp_path, plan, launch.spec)


def test_paid_context_run_requires_paired_proof_before_reading_any_archive(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="context-dry-runs"):
        launch.main(
            [
                "--condition",
                "v2-context-fixed-a",
                "--pool",
                str(tmp_path),
                "--ledger",
                str(tmp_path / "ledger"),
                "--start-from",
                str(tmp_path / "previous"),
                "--execute-paid-run",
            ]
        )


def test_a_context_checkpoint_records_memory_and_elapsed_time_per_attempt() -> None:
    from unittest.mock import Mock

    mock_cuda = Mock()
    mock_cuda.max_memory_allocated.return_value = 3 * 2**30
    clock = Mock(side_effect=[124.0, 126.0])
    timing = check.attempt_timer(10.0, 14.0, 250, clock, mock_cuda)
    event: dict[str, Any] = {"step": 500, "tables": 8}
    train = [{"context_windows": size} for size in (1, 1, 1, 1, 2, 2, 2, 2)]
    spec = launch.spec("v2-context-varied-b")
    launch.context_training.record(event, train, spec, None, timing)
    assert event["context_rows"] == 9216
    assert event["attempt"] == dict(
        seconds=110.0, staging_seconds=4.0, start_step=250, peak_gib=3.0
    )
    mock_cuda.max_memory_allocated.return_value = 4 * 2**30
    assert timing() == dict(seconds=112.0, staging_seconds=4.0, start_step=250, peak_gib=4.0)
    assert mock_cuda.synchronize.call_count == 2


def test_a_graceful_context_pause_reports_the_attempt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from unittest.mock import Mock

    import torch

    train = import_module("mixture367.tabicl_train")
    schedule = import_module("mixture367.mixture_schedule")
    before = launch.spec("v2-context-fixed-a")
    audit = dict(spec=before, schedule={}, schedule_sha256=schedule.digest({}))
    body = json.dumps(audit).encode()
    (tmp_path / "audit.json").write_bytes(body)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("signal.alarm", Mock())
    monkeypatch.setattr("signal.signal", Mock())
    monkeypatch.setattr(torch, "set_num_threads", Mock())
    monkeypatch.setattr(launch.typed_remote, "stage", Mock())
    monkeypatch.setattr(check, "initial", Mock(return_value=tmp_path))
    monkeypatch.setattr(torch.cuda, "synchronize", Mock())
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", Mock(return_value=5 * 2**30))
    monkeypatch.setattr("mixture367.pilot_metrics.memory_fields", Mock(return_value=""))
    out = tmp_path / "run"
    out.mkdir()
    (out / "metrics.jsonl").write_text('{"step":500}\n')
    run = Mock(side_effect=launch.typed_remote.SegmentPause)
    monkeypatch.setattr(train, "run", run)
    launch.worker(hashlib.sha256(body).hexdigest())
    assert callable(run.call_args.kwargs["attempt_metrics"])
    lines = capsys.readouterr().out.splitlines()
    [report] = [
        json.loads(s.removeprefix("stage=pause ")) for s in lines if s.startswith("stage=pause ")
    ]
    assert report["peak_gib"] == 5.0
    assert report["seconds"] >= 0
    assert report["staging_seconds"] >= 0
    assert report["start_step"] == 0
    assert report["stop_step"] == 500
    assert report == json.loads((out / "pause.json").read_bytes())
    assert not (tmp_path / "run/measurement.json").exists()


def test_detached_collection_includes_pause_only_for_an_incomplete_context_pass(
    tmp_path: Path,
) -> None:
    collector = import_module("mixture367.collect_reference")
    resume = import_module("mixture367.reference_resume")
    record = dict(spec=launch.spec("v2-context-varied-b"))
    raw = json.dumps(record).encode()
    (tmp_path / "audit.json").write_bytes(raw)
    (tmp_path / "metrics.jsonl").write_text('{"step":750}\n')
    (tmp_path / "schedule.json").write_text("{}")
    (tmp_path / "checkpoint.pt").write_bytes(b"fixture")
    pause = dict(start_step=500, stop_step=750, seconds=250, staging_seconds=44, peak_gib=10)
    (tmp_path / "pause.json").write_text(json.dumps(pause))
    expected = {p.name: resume.digest(p) for p in tmp_path.iterdir()}
    assert resume.retained(tmp_path, raw) == expected
    info = dict(
        record, audit_sha256=expected["audit.json"], schedule_sha256=expected["schedule.json"]
    )
    assert not collector.validate(expected, info)
    with pytest.raises(ValueError, match="manifest"):
        collector.validate(expected, dict(info, spec={}))
    with pytest.raises(ValueError, match="manifest"):
        collector.validate(
            {
                **expected,
                "measurement.json": "1" * 64,
                "classification.npz": "2" * 64,
                "regression.npz": "3" * 64,
            },
            info,
        )
