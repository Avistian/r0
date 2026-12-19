"""A terminal reservation must prove a coherent export, including after a continuation."""

import hashlib
import json
import sys
from argparse import Namespace
from importlib import import_module
from pathlib import Path
from typing import Any

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts"))
launch = import_module("mixture367.modal_reference")
train = import_module("mixture367.tabicl_train")
transfer = import_module("mixture367.tabicl_transfer")
study = import_module("mixture367.replacement")
digest = train.mixture_schedule.digest


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, sort_keys=True, separators=(",", ":")))


def evidence(folder: Path) -> None:
    names = (
        "audit.json",
        "schedule.json",
        "metrics.jsonl",
        "checkpoint.pt",
        "measurement.json",
        "classification.npz",
        "regression.npz",
    )
    write_json(
        folder / "manifest.json",
        {p: hashlib.sha256((folder / p).read_bytes()).hexdigest() for p in names},
    )


@pytest.mark.parametrize("resumed", [False, True])
def test_completed_runs_must_reconstruct_both_inference_exports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, resumed: bool
) -> None:
    build = train.build

    def scaled(spec: dict[str, Any], device: str) -> Any:
        return build(dict(spec, profile="cpu"), device)

    monkeypatch.setattr(train, "build", scaled)
    monkeypatch.setattr(transfer, "build", scaled)
    if not study.BUNDLE:
        monkeypatch.setattr(launch, "CONDITIONS", (*launch.CONDITIONS, *study.CONDITIONS))
    monkeypatch.setattr(
        study, "BUNDLE", dict(index="1" * 64, archive="2" * 64, size=42, files=10160)
    )
    name = "v2-new-fixed-a"
    spec = launch.spec(name)
    seed = spec["seed"]
    source = dict(
        evidence_key="a" * 32,
        revision=launch.context_probe.REVISION,
        schedule_sha256=launch.context_training.PINS[seed]["schedule"],
        audit_sha256="b" * 64,
    )
    monkeypatch.setattr(study, "PARENTS", {seed: digest(source)}, raising=False)
    schedule = dict(
        publications=dict(
            typed=study.BUNDLE["index"], **launch.typed_remote.typed_schedule.MONITORS
        ),
        training=[{"identity": str(i)} for i in range(10000)],
        validation=[],
    )
    audit: dict[str, Any] = dict(
        spec=spec,
        context_parent=source,
        query_sha256="3" * 64,
        support_sha256="4" * 64,
        distinct_training_tables=10000,
        training_views=dict(tables=10000, queries=2560000, context_rows=7680000),
        schedule=schedule,
        schedule_sha256=digest(schedule),
    )
    pin = dict(
        fixed=digest(schedule), queries=audit["query_sha256"], fixed_support=audit["support_sha256"]
    )
    monkeypatch.setattr(study, "PINS", {seed: pin})
    monkeypatch.setattr(
        study,
        "AUDITS",
        {key: (digest(audit) if key == name else "f" * 64) for key in study.CONDITIONS},
    )
    revision = "5" * 40
    history: list[dict[str, Any]] = [dict(step=i, tables=4 * i) for i in range(0, 2501, 250)]
    history[0]["initial_fingerprint"] = spec["initial_fingerprint"]
    history[0].update(study.INITIAL[seed])
    lines = [json.dumps(row) + "\n" for row in history]
    if resumed:
        audit["continuation"] = dict(
            step=250,
            revision=revision,
            evidence_key="c" * 32,
            files={"metrics.jsonl": hashlib.sha256("".join(lines[:2]).encode()).hexdigest()},
        )
    plan, raw = launch.plan_run(audit, revision, True)
    plan.update(evidence_key="d" * 32, context_checks=study.AUDITS, completed_new={})
    run = tmp_path / "completed"
    run.mkdir()
    ledger = tmp_path / "ledger"
    ledger.write_text(json.dumps(plan) + "\n")
    write_json(run / "app.json", dict(app_id="ap-fixture", revision=revision))
    write_json(run / "call.json", dict(call_id="fc-fixture"))
    write_json(run / "submission.json", plan)
    write_json(run / "schedule.json", schedule)
    (run / "audit.json").write_bytes(raw)
    (run / "metrics.jsonl").write_text("".join(lines))
    net = scaled(spec, "cpu")
    fingerprint = train.model.weight_fingerprint(net)
    state = dict(
        plan=dict(
            spec=spec,
            publication=schedule["publications"],
            validation=[],
            schedule_sha256=digest(schedule),
            train_order=train.training_order(schedule["training"]),
        ),
        model=net.state_dict(),
        optimizer=train.tabicl_optimization.build(net, spec).state_dict(),
        step=2500,
        history=history,
        fingerprint=fingerprint,
    )
    torch.save(state, run / "checkpoint.pt")
    train.tabicl_specialists.export(run, spec, net)
    write_json(
        run / "measurement.json",
        dict(
            spec=spec,
            status="MEASURED",
            diagnostic_only=True,
            steps=2500,
            tables=10000,
            query_targets=2560000,
            schedule_sha256=digest(schedule),
            start_step=250 if resumed else 0,
            measured_tables=9000 if resumed else 10000,
            fingerprint=fingerprint,
        ),
    )
    evidence(run)
    args = Namespace(execute_paid_run=True, ledger=ledger, completed_new=[run])
    next_run = dict(plan)
    study.verify_completed(args, next_run)
    assert next_run["completed_new"] == {name: plan["evidence_key"]}
    args.completed_new = [run, run]
    with pytest.raises(ValueError, match="duplicate"):
        study.verify_completed(args, next_run)
    args.completed_new = [run]
    args.execute_paid_run = False
    with pytest.raises(ValueError, match="paid"):
        study.verify_completed(args, next_run)
    args.execute_paid_run = True
    # Change one actual exported network and rehash the local manifest.
    substitute = scaled(dict(spec, seed=seed + 1), "cpu")
    path = run / "classification.npz"
    path.unlink()
    train.model.save_tabicl(substitute.classification, path)
    evidence(run)
    with pytest.raises(ValueError, match="inference weights"):
        study.verify_completed(args, next_run)


def test_missing_or_changed_step_zero_scores_stop_before_training_or_resume() -> None:
    for seed, expected in study.INITIAL.items():
        study.check_initial(seed, expected)
        for field in ("metrics", "balanced_validation"):
            altered = json.loads(json.dumps(expected))
            if field == "metrics":
                altered[field]["regression"]["mean"] += 0.001
            else:
                altered[field]["cells"]["history"]["binary"] += 0.001
            with pytest.raises(ValueError, match="initial validation"):
                study.check_initial(seed, altered)
            del altered[field]
            with pytest.raises(ValueError, match="initial validation"):
                study.check_initial(seed, altered)


def test_fresh_varied_retry_keeps_room_for_both_seeds_but_checkpoint_has_priority(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from decimal import Decimal

    guard = import_module("mixture367.reference_reservation")
    bank = "e" * 64
    fields = dict(
        typed_archive_sha256=bank,
        read_only={},
        modeled_usd="1.98519224",
        query_sha256="b" * 64,
        support_sha256="d" * 64,
    )
    monkeypatch.setattr(study, "BUNDLE", dict(index="1" * 64, archive=bank, size=42, files=10160))
    monkeypatch.setattr(study, "PINS", {36701: dict(queries="b" * 64, varied_support="d" * 64)})
    prior = [
        dict(fields, seed=seed, spec={"context_policy": "fixed"}, evidence_key=str(i) * 32)
        for i, seed in enumerate([36701, 36701, 36702, 36702])
    ]
    first = dict(
        fields,
        seed=36701,
        spec={"context_policy": "varied"},
        evidence_key="4" * 32,
        revision="a" * 40,
        audit_sha256="6" * 64,
        completed_new={"v2-new-fixed-a": "1" * 32, "v2-new-fixed-b": "3" * 32},
    )
    study.admit(first, prior, Decimal("246"), 250)
    folder = tmp_path / "no-call-1"
    folder.mkdir()
    write_json(folder / "submission.json", first)
    write_json(folder / "app.json", dict(revision=first["revision"], app_id="ap-fixture"))
    (folder / "submit.log").write_text(
        "ap-fixture\ncall = run.spawn(\nConflictError: The app is stopped or disabled\n"
    )
    assert guard.failed_spawn(folder, first)
    retry = dict(first, evidence_key="5" * 32)
    guard.check_start(tmp_path / "retry", retry, [first])
    with pytest.raises(ValueError, match="room"):
        study.admit(retry, [*prior, first], Decimal("248"), 250)
    study.admit(
        dict(retry, continuation={"evidence_key": "4" * 32}), [*prior, first], Decimal("248"), 250
    )


def test_only_aliases_of_the_same_outputs_directory_can_share_a_ledger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os
    import subprocess
    from unittest.mock import Mock

    roots = [tmp_path / "main checkout", tmp_path / "followup"]
    for root in roots:
        root.mkdir()
    (roots[0] / "outputs").mkdir()
    (roots[1] / "outputs").symlink_to(roots[0] / "outputs", target_is_directory=True)
    ledger = roots[0] / "outputs" / launch.modal_probe.LEDGER.name
    ledger.write_bytes(b"fixture")
    fields = b"".join(b"worktree " + os.fsencode(root) + b"\x00HEAD x\x00\x00" for root in roots)
    command = Mock(return_value=fields)
    monkeypatch.setattr(subprocess, "check_output", command)
    paths = study.ledger_paths()
    assert len(paths) == 1
    assert paths[0].samefile(ledger)
    (roots[1] / "outputs").unlink()
    (roots[1] / "outputs").mkdir()
    (roots[1] / "outputs" / ledger.name).write_bytes(b"fixture")
    assert len(study.ledger_paths()) == 2
