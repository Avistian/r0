"""Bound the paired length trial to the two completed synthetic runs and the common ledger."""

import json
import os
import sys
from decimal import Decimal
from importlib import import_module
from pathlib import Path
from types import ModuleType
from typing import cast

import pytest


@pytest.fixture
def launch(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    scripts = Path(__file__).parents[2] / "scripts"
    monkeypatch.setattr(sys, "path", [str(scripts), *sys.path])
    return import_module("mixture367.modal_reference")


def test_extra_pass_requires_a_matching_start_before_a_dry_run(
    launch: ModuleType, tmp_path: Path
) -> None:
    for name in ("v2-context-fixed-a", "v2-context-varied-b"):
        args = ["--condition", name, "--pool", str(tmp_path)]
        with pytest.raises(ValueError, match="start-from"):
            launch.main(args)
        with pytest.raises(ValueError, match="start-from"):
            launch.main([*args, "--start-from", str(tmp_path)])
    with pytest.raises(ValueError, match="start-from"):
        launch.main(["--pool", str(tmp_path), "--start-from", str(tmp_path)])
    with pytest.raises(ValueError, match="start-from"):
        launch.main(
            [
                "--condition",
                "v2-context-fixed-a",
                "--continue-from",
                str(tmp_path),
                "--start-from",
                str(tmp_path),
                "--ledger",
                str(tmp_path / "ledger"),
            ]
        )


def test_a_context_probe_checks_the_selected_bank_and_start_before_planning(
    launch: ModuleType, tmp_path: Path
) -> None:
    spec = launch.spec("v2-context-varied-b")
    with pytest.raises(ValueError, match="context"):
        launch.plan_run(dict(spec=spec, schedule={}, schedule_sha256="b" * 64), "a" * 40, False)
    with pytest.raises(ValueError, match="parent revision"):
        launch.plan_run(
            dict(
                spec=spec,
                schedule={},
                schedule_sha256="a" * 64,
                continuation=dict(step=250, revision="d" * 40),
            ),
            "e" * 40,
            True,
        )
    with pytest.raises(ValueError, match="start-from"):
        launch.preflight(tmp_path, "v2-context-varied-b")


@pytest.fixture
def trial_plans(launch: ModuleType) -> tuple[dict[str, object], dict[str, object]]:
    audit = "c" * 64
    key = "a" * 32
    study = launch.context_training.PINS[36701]
    checks: dict[str, str] = launch.context_training.AUDITS
    origin: dict[str, object] = dict(
        app="r0-367-tabicl-probe",
        environment="r0-367",
        evidence_volume="r0-367-evidence",
        mode="EXECUTE_REQUESTED",
        probe=True,
        diagnostic_only=True,
        seed=36701,
        revision="03efa5b8d96b114ea18b10220142b0e210c959dd",
        context_repeat=True,
        spec=launch.spec("v2-search-repeat-a"),
        segment=dict(start_step=8000, end_step=10000, total_steps=10000),
        schedule_sha256=study["schedule"],
        audit_sha256=audit,
        evidence_key=key,
        modeled_usd="1.98519224",
        cumulative_limit_usd=250,
        spent_usd="224.56881552",
        reserved_total_usd="226.55400776",
    )
    source = {k: origin[k] for k in ("evidence_key", "revision", "audit_sha256", "schedule_sha256")}
    trial = dict(origin)
    for k in ("segment", "context_repeat", "spent_usd", "reserved_total_usd"):
        del trial[k]
    trial.update(
        spec=launch.spec("v2-context-varied-a"),
        context_parent=source,
        revision="d" * 40,
        schedule_sha256=study["varied"],
        audit_sha256=checks["v2-context-varied-a"],
        evidence_key="b" * 32,
    )
    return origin, trial


def test_locked_ledger_requires_both_pairs_and_rejects_repeated_starts(
    launch: ModuleType,
    tmp_path: Path,
    trial_plans: tuple[dict[str, object], dict[str, object]],
) -> None:
    from argparse import Namespace

    guard = launch.modal_probe
    ledger = tmp_path / "ledger"
    origin, trial = trial_plans
    study = launch.context_training.PINS[36701]
    checks: dict[str, str] = launch.context_training.AUDITS
    source = cast(dict[str, object], trial["context_parent"])
    args = Namespace(out=tmp_path / "first", spent_usd="227")
    ledger.write_text(json.dumps(origin) + "\n")
    before = ledger.read_bytes()
    with pytest.raises(ValueError, match="dry runs"):
        guard.reserve(args, trial, ledger=ledger)
    trial["context_checks"] = checks
    wrong = {**checks, "v2-context-varied-b": "3" + checks["v2-context-varied-b"][1:]}
    at_risk = dict(trial, context_checks=wrong)
    with pytest.raises(ValueError, match="dry runs"):
        guard.reserve(args, at_risk, ledger=ledger)
    with pytest.raises(ValueError, match="context"):
        guard.reserve(
            args, dict(trial, context_parent=dict(source, evidence_key="f" * 32)), ledger=ledger
        )
    args.spent_usd = "231"
    with pytest.raises(ValueError, match="room"):
        guard.reserve(args, trial, ledger=ledger)
    assert ledger.read_bytes() == before
    assert not args.out.exists()
    args.spent_usd = "94"
    guard.reserve(args, trial, ledger=ledger)
    args.out = tmp_path / "duplicate"
    with pytest.raises(ValueError, match="already"):
        guard.reserve(args, dict(trial, evidence_key="d" * 32), ledger=ledger)
    assert not args.out.exists()
    total = json.loads(ledger.read_text().splitlines()[-1])["reserved_total_usd"]
    assert Decimal(total) == Decimal("228.53920000")
    second = dict(
        trial,
        spec=launch.spec("v2-context-fixed-a"),
        schedule_sha256=study["fixed"],
        evidence_key="f" * 32,
        audit_sha256=checks["v2-context-fixed-a"],
    )
    with pytest.raises(ValueError, match="revision"):
        guard.reserve(args, dict(second, revision="e" * 40), ledger=ledger)
    with pytest.raises(ValueError, match="dry runs"):
        guard.reserve(args, dict(second, audit_sha256="c" * 64), ledger=ledger)
    guard.reserve(args, second, ledger=ledger)
    args.out = tmp_path / "resume"
    with pytest.raises(ValueError, match="continuation"):
        guard.reserve(
            args,
            dict(trial, continuation=dict(evidence_key="f" * 32), evidence_key="1" * 32),
            ledger=ledger,
        )
    child = dict(trial, continuation=dict(evidence_key="b" * 32), evidence_key="2" * 32)
    guard.reserve(args, child, ledger=ledger)
    args.out = tmp_path / "another"
    with pytest.raises(ValueError, match="continuation"):
        guard.reserve(args, dict(child, evidence_key="3" * 32), ledger=ledger)
    assert len(ledger.read_text().splitlines()) == 4


def test_context_collection_checks_the_parent_audit_and_schedule(
    launch: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from hashlib import sha256

    collector = import_module("mixture367.collect_reference")
    inputs = import_module("mixture367.typed_schedule")
    split = import_module("mixture367.mixture_schedule")
    spec = launch.spec("v2-context-varied-b")
    pin = launch.context_training.PINS[36702]
    schedule = dict(publications=dict(typed=spec["graph_index"], **inputs.MONITORS))
    digest = split.digest(schedule)
    monkeypatch.setitem(pin, "varied", digest)
    start = dict(
        evidence_key="a" * 32,
        revision="03efa5b8d96b114ea18b10220142b0e210c959dd",
        audit_sha256=sha256(b"checked").hexdigest(),
        schedule_sha256=pin["schedule"],
    )
    audit = dict(
        spec=spec,
        context_parent=start,
        query_sha256=pin["queries"],
        support_sha256=pin["varied_support"],
        distinct_training_tables=10000,
        schedule=schedule,
        schedule_sha256=digest,
        training_views=dict(tables=10000, queries=2560000, context_rows=15360000),
    )
    with pytest.raises(ValueError, match="context"):
        launch.plan_run(audit, "c" * 40, True)
    monkeypatch.setitem(launch.context_training.AUDITS, "v2-context-varied-b", split.digest(audit))
    plan, raw = launch.plan_run(audit, "c" * 40, True)
    assert json.loads(raw) == audit
    assert plan["context_parent"] == start
    assert "context_repeat" not in plan
    assert plan["read_only"] == {}
    assert (
        plan["typed_archive_sha256"]
        == "b176e3ea3f21ab7c30f01a472d6d8628981dd844ed52e4cece8265766e7d81ef"
    )
    assert Decimal("0") < Decimal(plan["modeled_usd"]) < Decimal("2")
    path = tmp_path / start["evidence_key"]
    path.mkdir()
    (path / "audit.json").write_bytes(b"checked")
    assert launch.context_probe.initial(tmp_path, audit) == path
    (path / "audit.json").write_bytes(b"tamper")
    with pytest.raises(ValueError, match="context parent"):
        launch.context_probe.initial(tmp_path, audit)
    assert launch.context_probe.initial(tmp_path, dict(audit, continuation=dict(step=250))) is None
    with pytest.raises(ValueError, match="context"):
        launch.plan_run(
            dict(audit, context_parent=dict(start, evidence_key="../outside")), "c" * 40, False
        )
    with pytest.raises(ValueError, match="context"):
        launch.plan_run(dict(audit, schedule=dict(schedule, training=[])), "c" * 40, False)
    ledger = tmp_path / "ledger"
    run = tmp_path / "local"
    run.mkdir()
    record = dict(plan, evidence_key="2" * 32, cumulative_limit_usd=250)
    ledger.write_text(json.dumps(record) + "\n")
    (run / "submission.json").write_text(json.dumps(record))
    (run / "app.json").write_text(json.dumps(dict(revision="c" * 40, app_id="ap-test")))
    (run / "call.json").write_text(json.dumps(dict(call_id="fc-test")))
    assert collector.reservation(run, ledger) == (record, "fc-test")
    continued = dict(audit, continuation=dict(step=250, revision="c" * 40))
    assert launch.plan_run(continued, "c" * 40, False)[0]["updates"] == 2500


def test_only_a_proven_prelaunch_failure_can_precede_a_new_context_revision(
    launch: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    trial_plans: tuple[dict[str, object], dict[str, object]],
) -> None:
    import hashlib
    from argparse import Namespace

    rules = import_module("mixture367.reference_reservation")
    guard = launch.modal_probe
    ledger = tmp_path / "ledger"
    origin, trial = trial_plans
    trial.update(linked_readonly_archive=True, context_checks=launch.context_training.AUDITS)
    ledger.write_text(json.dumps(origin) + "\n")
    folder = tmp_path / "no-call-source"
    args = Namespace(out=folder, spent_usd="94")
    guard.reserve(args, trial, ledger=ledger)
    record = json.loads(ledger.read_text().splitlines()[-1])
    before = ledger.read_bytes()
    retry = dict(trial, revision="e" * 40, evidence_key="f" * 32)
    args.out = tmp_path / "repaired"
    log = (
        "https://modal.com/apps/example/r0-367/ap-test\n"
        "with modal.enable_output(), app.run(environment_name=environment, detach=detached):\n"
        "in __aenter__\nmodal.exception.ExecutionError: "
        "/tmp/x/source.tar was modified during build process.\n"
    )
    status = dict(app_id="ap-test", state="stopped", tasks="0", description=trial["app"])

    def fixture(trace: str, **updates: str) -> None:
        (folder / "submit.log").write_text(trace)
        (folder / "provider.json").write_text(json.dumps([{**status, **updates}]))
        monkeypatch.setattr(
            rules,
            "BUILD_REFUSAL",
            {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.iterdir()},
        )

    for latest in (dict(tasks="1"), dict(state="running"), dict(app_id="ap-other")):
        fixture(log, **latest)
        with pytest.raises(ValueError, match="revision"):
            guard.reserve(args, retry, ledger=ledger)
    for bad in (
        log + "stage=result waiting",
        log + "call = run.spawn(",
        log.replace("__aenter__", "worker"),
    ):
        fixture(bad)
        assert not rules.context_build_failed(folder, record)
    fixture(log)
    assert rules.context_build_failed(folder, record)
    for name in ("no-call-other", "former-attempt"):
        other = tmp_path / name
        other.mkdir()
        (other / "submission.json").write_text(json.dumps(record))
        (other / "call.json").write_text('{"call_id":"fc-conflict"}')
        with pytest.raises(ValueError, match="revision"):
            guard.reserve(args, retry, ledger=ledger)
        assert ledger.read_bytes() == before
        other.chmod(0)
        try:
            if not os.access(other, os.X_OK):
                assert not rules.unique_build_refusal(tmp_path, record)
        finally:
            other.chmod(0o700)
        (other / "submission.json").write_text(json.dumps(dict(record, evidence_key="0" * 32)))
    assert not rules.context_build_failed(folder, dict(record, revision="9" * 40))
    assert not rules.context_build_failed(folder, dict(record, audit_sha256="7" * 64))
    for file in ("call.json", "app.json", "measurement.json"):
        (folder / file).write_text("{}")
        with pytest.raises(ValueError, match="revision"):
            guard.reserve(args, retry, ledger=ledger)
        (folder / file).unlink()
    trace = folder / "submit.log"
    trace.rename(tmp_path / "trace")
    trace.symlink_to(tmp_path / "trace")
    assert not rules.context_build_failed(folder, record)
    trace.unlink()
    trace.write_text(log + " ")
    with pytest.raises(ValueError, match="revision"):
        guard.reserve(args, retry, ledger=ledger)
    trace.write_text(log)
    args.spent_usd = "231"
    with pytest.raises(ValueError, match="room"):
        guard.reserve(args, retry, ledger=ledger)
    assert not args.out.exists()
    assert ledger.read_bytes() == before
    args.spent_usd = "94"
    guard.reserve(args, retry, ledger=ledger)
    assert ledger.read_bytes().startswith(before)
    assert json.loads(ledger.read_text().splitlines()[-1])["reserved_total_usd"] == "230.52439224"
    args.out = tmp_path / "duplicate"
    with pytest.raises(ValueError, match="already"):
        guard.reserve(args, dict(retry, evidence_key="5" * 32), ledger=ledger)
    with pytest.raises(ValueError, match="revision"):
        guard.reserve(args, dict(trial, evidence_key="6" * 32), ledger=ledger)
    args.out = tmp_path / "repaired" / "continuation"
    guard.reserve(
        args,
        dict(retry, continuation=dict(evidence_key="f" * 32), evidence_key="7" * 32),
        ledger=ledger,
    )
    assert len(ledger.read_text().splitlines()) == 4
