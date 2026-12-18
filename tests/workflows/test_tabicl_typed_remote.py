"""An offline provider test for the fixed, synthetic graph comparison."""

import hashlib
import json
import shlex
import signal
import sys
from decimal import Decimal
from importlib import import_module
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock, call

import pytest


@pytest.fixture
def launch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[ModuleType, ModuleType, Path]:
    scripts = Path(__file__).parents[2] / "scripts"
    monkeypatch.setattr(sys, "path", [str(scripts), *sys.path])
    probe = import_module("mixture367.modal_reference")
    typed = import_module("mixture367.typed_remote")
    src = tmp_path / "synthetic.zip"
    data = b"synthetic test data"
    src.write_bytes(data)
    pins = dict(
        archive=hashlib.sha256(data).hexdigest(),
        index="b" * 64,
        size=len(data),
        files=10160,
    )
    path = tmp_path / "pins.json"
    path.write_text(json.dumps(pins))
    monkeypatch.setattr(typed, "PINS", typed.read_pins(path))
    monkeypatch.setattr(probe, "CONDITIONS", tuple(set(probe.CONDITIONS) | set(typed.BASES)))
    return probe, typed, src


def test_stop_before_spending_the_tail_on_unsavable_updates(
    launch: tuple[ModuleType, ModuleType, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    _, typed, _ = launch
    # Staging and initialization already used 260 seconds. The earlier timed-out
    # run reached 2,352 updates but only completed its checkpoint at 2,000.
    clock = Mock(side_effect=[260, 600, 916, 1252, 1570])
    before = typed.interval_guard(1800, clock)
    for step in (0, 500, 1000, 1500):
        before(step)
    with pytest.raises(typed.SegmentPause):
        before(2000)
    output = capsys.readouterr().out
    assert "checkpoint=2000" in output
    assert "remaining_seconds=230.0" in output
    assert "fastest_seconds=316.0" in output


def test_a_slow_interval_alone_does_not_stop_a_continuation(
    launch: tuple[ModuleType, ModuleType, Path],
) -> None:
    _, typed, _ = launch
    clock = Mock(side_effect=[40, 240, 450, 900, 1100, 1300, 1600])
    before = typed.interval_guard(1800, clock)
    for step in (5000, 5500, 6000, 6500, 7000, 7500, 8000):
        before(step)
    assert clock.call_count == 7


def test_leave_time_for_the_boundary_export_after_a_variable_interval(
    launch: tuple[ModuleType, ModuleType, Path],
) -> None:
    _, typed, _ = launch
    before = typed.interval_guard(1800, Mock(side_effect=[1300, 1420, 1610]), export_start=4500)
    before(3500)
    before(4000)
    # 190 seconds remains. The fastest recent interval was 120 seconds,
    # but repeating the last one would leave no time for an inference export.
    with pytest.raises(typed.SegmentPause):
        before(4500)
    short = typed.interval_guard(1800, Mock(side_effect=[1410, 1600]), export_start=9500)
    short(9000)
    with pytest.raises(typed.SegmentPause):
        short(9500)
    ready = typed.interval_guard(1800, Mock(side_effect=[1250, 1420, 1580]), export_start=9500)
    for step in (8500, 9000, 9500):
        ready(step)
    # A reservation starting at the last interval must always be able to proceed.
    typed.interval_guard(1800, Mock(return_value=100), export_start=9500)(9500)


def test_worker_keeps_hard_alarm_and_never_promotes_a_pause_to_a_measurement(
    launch: tuple[ModuleType, ModuleType, Path],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    probe, typed, _ = launch
    schedules = import_module("mixture367.mixture_schedule")
    training = import_module("mixture367.tabicl_train")
    settings = probe.spec("v2-typed-a")
    inputs = {"publications": {"typed": settings["graph_index"]}}
    data = dict(spec=settings, schedule=inputs, schedule_sha256=schedules.digest(inputs))
    raw = json.dumps(data).encode()
    monkeypatch.chdir(tmp_path)
    (tmp_path / "audit.json").write_bytes(raw)
    stage, guard, alarm, export = Mock(), Mock(), Mock(), Mock()
    run = Mock(side_effect=typed.SegmentPause)
    monkeypatch.setattr(typed, "stage", stage)
    monkeypatch.setattr(typed, "interval_guard", guard)
    monkeypatch.setattr(training, "run", run)
    monkeypatch.setattr(training.tabicl_specialists, "export", export)
    monkeypatch.setattr(training.torch, "set_num_threads", Mock())
    with monkeypatch.context() as scoped:
        scoped.setattr(signal, "alarm", alarm)
        scoped.setattr(signal, "signal", Mock())
        probe.worker(hashlib.sha256(raw).hexdigest())
    assert alarm.call_args_list == [call(1800), call(0)]
    stage.assert_called_once_with(Path("staged"), data)
    assert run.call_args.kwargs["before_interval"] is guard.return_value
    assert guard.call_args.kwargs["export_start"] == 4500
    assert run.call_args.kwargs["stop"] == 5000
    assert "paused retaining checkpoint" in capsys.readouterr().out
    export.assert_not_called()
    assert not (tmp_path / "run/measurement.json").exists()


@pytest.mark.parametrize("letter", ["a", "b"])
def test_match_the_original_training_spec_and_budget(
    launch: tuple[ModuleType, ModuleType, Path], letter: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    probe, typed, _ = launch
    schedule = import_module("mixture367.typed_schedule")
    control = probe.spec(f"v2-10000-{letter}")
    settings = probe.spec(f"v2-typed-{letter}")
    assert settings == {
        **control,
        "mixture": schedule.VERSION,
        "graph_index": typed.PINS["index"],
        "segment_steps": 5000,
    }
    inputs = dict(publications=dict(typed=typed.PINS["index"], **schedule.MONITORS))
    audit = dict(
        spec=settings, schedule=inputs, schedule_sha256="plan", distinct_training_tables=10000
    )
    for start in (0, 5000, 9000):
        current = (
            dict(audit, continuation=dict(step=start, revision="revision")) if start else audit
        )
        plan, raw = probe.plan_run(current, "revision", False)
        assert plan["mode"] == "DRY_RUN"
        assert plan["read_only"] == {}
        assert plan["typed_archive_sha256"] == typed.PINS["archive"]
        assert plan["updates"] == min(5000, 10000 - start)
        assert plan["segment"]["start_step"] == start
        assert plan["distinct_training_tables"] == 10000
        assert plan["timeout"] == 2100
        assert plan["seconds"] == 1800
        assert 0 < Decimal(plan["modeled_usd"]) < 2
        assert json.loads(raw) == current
    with pytest.raises(ValueError, match="unexpected"):
        probe.plan_run(dict(audit, spec=dict(settings, graph_index="d" * 64)), "revision", True)
    with pytest.raises(ValueError, match="publication"):
        probe.plan_run(dict(audit, schedule=dict(publications={"unknown": "x"})), "revision", True)
    training = import_module("mixture367.tabicl_train")
    run = Mock()
    monkeypatch.setattr(training, "run", run)
    reference = import_module("mixture367.tabicl_reference")
    monkeypatch.setattr(sys, "argv", shlex.split(reference.command(settings))[2:])
    training.main()
    assert run.call_args.args[2] == settings


def test_fail_before_account_check_and_reservation_for_any_other_bytes(
    launch: tuple[ModuleType, ModuleType, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    probe, typed, src = launch
    reserve, account, preflight = Mock(), Mock(), Mock()
    monkeypatch.setattr(probe.modal_probe, "reserve", reserve)
    monkeypatch.setattr(probe, "personal_account", account)
    monkeypatch.setattr(probe, "preflight", preflight)
    monkeypatch.setenv("I_APPROVED_PAID_RUN", "yes")
    flags = ["--pool", "x", "--execute-paid-run", "--personal-workspace", "example"]
    with pytest.raises(ValueError, match="archive"):
        probe.main([*flags, "--condition", "v2-typed-a"])
    flags.extend(["--typed-archive", str(src)])
    with pytest.raises(ValueError, match="archive"):
        probe.main([*flags, "--condition", "v2-10000-a"])
    typed.check("v2-typed-a", src)
    src.write_bytes(b"X" * typed.PINS["size"])
    with pytest.raises(ValueError, match="digest"):
        probe.main([*flags, "--condition", "v2-typed-a"])
    preflight.assert_not_called()
    account.assert_not_called()
    reserve.assert_not_called()


def test_stage_only_a_second_verified_copy_and_check_remote_schedule(
    launch: tuple[ModuleType, ModuleType, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    probe, typed, src = launch
    schedule = import_module("mixture367.typed_schedule")
    bundle = import_module("mixture367.typed_bundle")
    settings = probe.spec("v2-typed-a")
    audit = dict(
        spec=settings,
        schedule=dict(publications=dict(typed=typed.PINS["index"], **schedule.MONITORS)),
        schedule_sha256="plan",
        distinct_training_tables=10000,
    )
    plan, _ = probe.plan_run(audit, "revision", True)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    new = typed.prepare_upload(src, scratch, plan)
    assert new == scratch / "graph.zip"
    assert not new.samefile(src)
    assert (scratch / "graph.zip").read_bytes() == src.read_bytes()
    with pytest.raises(ValueError, match="unexpected"):
        typed.prepare_upload(src, tmp_path, dict(plan, typed_archive_sha256="x"))
    src.write_bytes(b"Y" * typed.PINS["size"])
    with pytest.raises(ValueError, match="digest"):
        typed.prepare_upload(src, tmp_path, plan)
    stage, manifest = Mock(), Mock(return_value=audit["schedule"])
    monkeypatch.setattr(bundle, "stage", stage)
    monkeypatch.setattr(schedule, "manifest", manifest)
    typed.stage(tmp_path, audit)
    stage.assert_called_once_with(
        Path(typed.REMOTE), tmp_path, typed.PINS["index"], typed.PINS["archive"]
    )
    manifest.return_value = {"different": "order"}
    with pytest.raises(ValueError, match="different"):
        typed.stage(tmp_path, audit)


def test_typed_condition_requires_both_pins(
    launch: tuple[ModuleType, ModuleType, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, typed, _ = launch
    path = tmp_path / "new.json"
    assert typed.read_pins(path) is None
    for changes in (dict(index=""), dict(files=10159), dict(size=0), dict(archive="../x")):
        path.write_text(json.dumps(dict(typed.PINS, **changes)))
        with pytest.raises(ValueError, match="pin"):
            typed.read_pins(path)
    monkeypatch.setattr(typed, "PINS", None)
    with pytest.raises(ValueError, match="pin"):
        typed.check("v2-typed-a", tmp_path)


def test_distinct_source_check_includes_the_held_out_monitors(
    launch: tuple[ModuleType, ModuleType, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    probe, typed, _ = launch
    schedules = import_module("mixture367.mixture_schedule")
    graphs = import_module("mixture367.typed_schedule")
    windows = import_module("mixture367.training_windows")
    cfg = probe.spec("v2-typed-a")
    rows = [
        {
            "identity": f"i{j}",
            "source_sha256": f"s{j}",
            "sha256": f"p{j}",
            "task_type": ("binary", "multiclass", "regression")[j % 3],
        }
        for j in range(10160)
    ]
    held = dict(validation=rows[10000:10064], balanced_validation=rows[10064:])
    pins = {k: schedules.digest(v) for k, v in held.items()}
    monkeypatch.setattr(graphs, "MONITORS", pins)
    plan = dict(
        publications=dict(typed=typed.PINS["index"], **pins),
        training=windows.expand(rows[:10000], cfg["seed"]),
        test=list[str](),
        **held,
    )
    result = typed.summary(plan, cfg)
    assert result["distinct_training_tables"] == 10000
    assert result["schedule_sha256"] == schedules.digest(plan)
    for key in ("identity", "source_sha256", "sha256", "task_type"):
        changed = [dict(rows[0], **{key: rows[10000][key]}), *rows[1:10000]]
        invalid = dict(plan, training=windows.expand(changed, cfg["seed"]))
        with pytest.raises(ValueError, match="overlapping"):
            typed.summary(invalid, cfg)


@pytest.mark.parametrize("mutate", [False, True])
def test_paid_launcher_reserves_only_after_the_private_copy_is_verified(
    launch: tuple[ModuleType, ModuleType, Path],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    mutate: bool,
) -> None:
    probe, typed, src = launch
    settings = probe.spec("v2-typed-a")
    audit = dict(
        spec=settings,
        schedule=dict(
            publications=dict(typed=typed.PINS["index"], **typed.typed_schedule.MONITORS)
        ),
        schedule_sha256="plan",
        distinct_training_tables=10000,
    )
    out = tmp_path / "evidence"
    ledger = tmp_path / "ledger"
    previous = '{"spent_usd":"1","modeled_usd":"1"}\n'
    ledger.write_text(previous)

    def account(_user: str) -> None:
        if mutate:
            src.write_bytes(b"X" * typed.PINS["size"])

    submit = Mock()
    monkeypatch.setattr(probe.probe_provider, "_submit", submit)
    monkeypatch.setattr(probe, "personal_account", account)
    monkeypatch.setattr(probe, "preflight", Mock(return_value=audit))
    monkeypatch.setattr(probe.subprocess, "check_output", Mock(return_value="a" * 40))
    monkeypatch.setenv("I_APPROVED_PAID_RUN", "yes")
    flags = [
        "--condition",
        "v2-typed-a",
        "--execute-paid-run",
        "--personal-workspace",
        "example",
        "--pool",
        "x",
        "--typed-archive",
        str(src),
        "--out",
        str(out),
        "--ledger",
        str(ledger),
        "--spent-usd",
        "2",
    ]
    if mutate:
        with pytest.raises(ValueError, match="digest"):
            probe.main(flags)
        assert ledger.read_text() == previous
        assert not out.exists()
        submit.assert_not_called()
    else:
        probe.main(flags)
        submit.assert_called_once()
        receipts = ledger.read_text().splitlines()
        assert len(receipts) == 2
        assert json.loads(receipts[1]) == json.loads((out / "submission.json").read_bytes())
