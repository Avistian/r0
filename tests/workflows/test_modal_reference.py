"""Offline-only checks for the bounded synthetic transformer probe."""

import hashlib
import json
import os
import sys
from decimal import Decimal
from importlib import import_module
from pathlib import Path
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts"))
probe = import_module("mixture367.modal_reference")
reference = import_module("mixture367.tabicl_reference")


def test_standalone_recipes_replay_the_requested_transformer_without_changing_exposure() -> None:
    for arm in reference.ARMS:
        original = reference.recipe(arm, 36702)
        assert original["schedule_version"] == 3
        assert "encoding" not in original
        current = reference.recipe(
            arm, 36702, "discrete-v1", schedule_version=4, encoding="equivariant-pairs"
        )
        assert current == {
            **original,
            "schedule_version": 4,
            "encoding": "equivariant-pairs",
            "observation": "discrete-v1",
        }
        args = reference.command(current)
        assert "--encoding equivariant-pairs" in args
        assert "--observation discrete-v1" in args
        assert "--schedule-version 4" in args
        assert f"--mixture {arm} " in args


@pytest.mark.parametrize("override", [dict(schedule_version=4), dict(encoding="pairs")])
def test_archived_observation_check_refuses_another_recipe(
    tmp_path: Path, override: dict[str, object]
) -> None:
    with pytest.raises(ValueError, match="archived"):
        reference.check(tmp_path, runs=tmp_path, **override)


def test_only_pinned_synthetic_sources_and_a_bounded_quote() -> None:
    settings = probe.spec()
    assert settings["observation"] == "nominal-v1"
    assert settings["schedule_version"] == 3
    assert settings["steps"] * settings["batch"] * settings["queries"] == 819200
    assert settings["context"] == 3072
    assert settings["checkpoint_activations"]
    args = reference.command(reference.recipe("history", 36701, "nominal-v1"))
    assert "--context-stage 768 512" in args
    assert "--initial" not in args
    assert "--extend-from" not in args
    audit = dict(spec=settings, schedule={"publications": {}}, schedule_sha256="schedule")
    plan, raw = probe.plan_run(audit, "commit", False)
    assert plan["mode"] == "DRY_RUN"
    assert set(plan["read_only"].values()) == {f"/mnt/s1/{arm}" for arm in reference.ARMS}
    assert Decimal("1.85") < Decimal(plan["modeled_usd"]) < 2
    assert hashlib.sha256(raw).hexdigest() == plan["audit_sha256"]
    assert json.loads(raw) == audit


@pytest.mark.parametrize("encoding", ["equivariant-pairs", "relative"])
def test_screened_probe_changes_only_data_policy_and_learned_encoding(encoding: str) -> None:
    current = probe.spec(encoding)
    original = probe.spec()
    original.pop("observation")
    assert current == {**original, "encoding": encoding, "schedule_version": 4}
    audit = dict(spec=current, schedule={"publications": {}}, schedule_sha256="schedule")
    plan, raw = probe.plan_run(audit, "commit", False)
    assert plan["mode"] == "DRY_RUN"
    assert plan["updates"] == 200
    assert Decimal(plan["modeled_usd"]) < 2
    assert json.loads(raw)["spec"] == current
    with pytest.raises(ValueError, match="unexpected"):
        probe.plan_run(dict(audit, spec=dict(current, steps=201)), "commit", True)
    with pytest.raises(ValueError, match="unexpected"):
        probe.spec("unbounded")


def test_paper_size_pretraining_uses_unmodified_backbones_and_bounded_stage_one_views() -> None:
    settings = probe.spec("paper-stage1")
    assert settings["profile"] == "paper"
    assert settings["separate_tasks"] is True
    assert settings.get("encoding", "rank") == "rank"
    assert "observation" not in settings
    assert settings["context"] == 768
    assert settings["queries"] == 256
    assert settings["steps"] == 200
    assert settings["batch"] == 4
    assert settings["schedule_version"] == 4
    assert settings["validation_mix"] == "balanced-v1"
    assert settings["lr"] == 0.0008
    assert settings["optimizer"] == "muon"
    assert settings["precision"] == "fp32"
    audit = dict(spec=settings, schedule={"publications": {}}, schedule_sha256="schedule")
    plan, raw = probe.plan_run(audit, "commit", False)
    assert json.loads(raw)["spec"] == settings
    assert plan["mode"] == "DRY_RUN"
    assert Decimal("1.98") < Decimal(plan["modeled_usd"]) < 2
    with pytest.raises(ValueError, match="unexpected"):
        probe.plan_run(dict(audit, spec=dict(settings, profile="small")), "commit", True)


def test_reproduction_command_emits_flags_and_preserves_the_pinned_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import shlex

    training = import_module("mixture367.tabicl_train")
    run = Mock()
    monkeypatch.setattr(training, "run", run)
    for name in probe.CONDITIONS:
        settings = probe.spec(name)
        command = shlex.split(reference.command(dict(settings, resume=False)))
        assert command[:3] == ["python", "-m", "mixture367.tabicl_train"]
        monkeypatch.setattr(sys, "argv", command[2:])
        training.main()
        assert run.call_args.args[2] == settings
        assert run.call_args.kwargs["resume"] is False


def test_new_launcher_requires_approval_an_existing_ledger_and_account(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("I_APPROVED_PAID_RUN", raising=False)
    audit = dict(spec=probe.spec(), schedule={"publications": {}}, schedule_sha256="schedule")
    monkeypatch.setattr(probe, "preflight", Mock(return_value=audit))
    monkeypatch.setenv("MODAL_IMAGE_BUILDER_VERSION", "2024.10")

    def check_builder(*values: object, **options: object) -> None:
        assert os.environ["MODAL_IMAGE_BUILDER_VERSION"] == "2025.06"

    submit = Mock(side_effect=check_builder)
    monkeypatch.setattr(probe.probe_provider, "_submit", submit)
    ledger = tmp_path / "ledger"
    out = tmp_path / "capture"
    args = [
        "--pool",
        str(tmp_path),
        "--ledger",
        str(ledger),
        "--spent-usd",
        "7",
        "--out",
        str(out),
        "--personal-workspace",
        "test",
    ]
    probe.main(args)
    args.append("--execute-paid-run")
    with pytest.raises(ValueError, match="I_APPROVED"):
        probe.main(args)
    monkeypatch.setenv("I_APPROVED_PAID_RUN", "yes")
    with pytest.raises(ValueError, match="existing"):
        probe.main(args)
    ledger.write_text('{"spent_usd":"62","modeled_usd":"2"}\n')
    monkeypatch.setattr(probe, "personal_account", Mock(side_effect=ValueError("wrong account")))
    with pytest.raises(ValueError, match="wrong account"):
        probe.main(args)
    monkeypatch.setattr(probe, "personal_account", Mock())
    with pytest.raises(ValueError, match="reservation"):
        probe.main(args)
    with pytest.raises(ValueError, match="cumulative cap"):
        probe.main(args + ["--spent-usd", "64"])
    submit.assert_not_called()
    assert not out.exists()
    ledger.write_text('{"spent_usd":"10","modeled_usd":"3"}\n')
    probe.main(args)
    submit.assert_called_once()
    assert os.environ["MODAL_IMAGE_BUILDER_VERSION"] == "2024.10"
    record = json.loads((out / "submission.json").read_bytes())
    assert Decimal(record["reserved_total_usd"]) == Decimal(13) + Decimal(record["modeled_usd"])
    assert len(ledger.read_text().splitlines()) == 2


@pytest.mark.parametrize("ceiling", [150, 200, 250])
def test_authorized_limit_counts_previous_reservations_and_never_raises_probe_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ceiling: int
) -> None:
    audit = dict(
        spec=probe.spec("v2-2500-a"), schedule={"publications": {}}, schedule_sha256="plan"
    )
    monkeypatch.setattr(probe, "preflight", Mock(return_value=audit))
    monkeypatch.setattr(probe, "personal_account", Mock())
    submit = Mock(side_effect=TimeoutError)
    monkeypatch.setattr(probe.probe_provider, "_submit", submit)
    monkeypatch.setenv("I_APPROVED_PAID_RUN", "yes")
    ledger = tmp_path / "ledger"
    ledger.write_text('{"spent_usd":"62","modeled_usd":"2"}\n')
    args = [
        "--condition",
        "v2-2500-a",
        "--pool",
        str(tmp_path),
        "--ledger",
        str(ledger),
        "--execute-paid-run",
        "--personal-workspace",
        "test",
        "--spent-usd",
        str(ceiling - 2),
    ]
    out = tmp_path / "first"
    with pytest.raises(ValueError, match="65 USD"):
        probe.main([*args, "--out", str(out)])
    args.extend(["--cumulative-limit-usd", str(ceiling)])
    with pytest.raises(TimeoutError):
        probe.main([*args, "--out", str(out)])
    record = json.loads((out / "submission.json").read_bytes())
    assert record["cumulative_limit_usd"] == ceiling
    cost = Decimal(record["modeled_usd"])
    assert 0 < cost < 2
    assert Decimal(record["reserved_total_usd"]) == ceiling - 2 + cost
    retry = tmp_path / "retry"
    with pytest.raises(ValueError, match=f"{ceiling} USD cumulative reservation"):
        probe.main([*args, "--spent-usd", "11", "--out", str(retry)])
    with pytest.raises(ValueError, match=f"{ceiling} USD cumulative cap"):
        probe.main([*args, "--spent-usd", str(ceiling - 1), "--out", str(retry)])
    with pytest.raises(SystemExit):
        probe.main([*args, "--cumulative-limit-usd", str(ceiling + 1), "--out", str(retry)])
    assert not retry.exists()
    assert len(ledger.read_text().splitlines()) == 2
    submit.assert_called_once()
    monkeypatch.setattr(probe.modal_probe, "GPU", Decimal("0.001"))
    with pytest.raises(ValueError, match="less than 2"):
        probe.main([*args, "--out", str(retry)])
    submit.assert_called_once()
    for k, v in (("app", "unrelated"), ("probe", False), ("diagnostic_only", False)):
        with pytest.raises(ValueError, match="unexpected #367"):
            probe.modal_probe.cumulative_limit(dict(record, **{k: v}))


def test_profile_check_does_not_log_command_output(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    result = Mock(returncode=0, stdout="Workspace: test (wk-id)\nUser: test (id)\nToken: sentinel")
    monkeypatch.setattr(probe.subprocess, "run", Mock(return_value=result))
    probe.personal_account("test")
    with pytest.raises(ValueError, match="workspace"):
        probe.personal_account("other")
    result.stdout = "Workspace: test (wk-id)\nService User: test (id)\nToken: sentinel"
    with pytest.raises(ValueError, match="workspace"):
        probe.personal_account("test")
    captured = capsys.readouterr()
    assert "sentinel" not in captured.out + captured.err


def test_staging_validates_even_when_source_has_changed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    src = tmp_path / "source"
    for arm in reference.ARMS:
        path = src / arm / "pool"
        (path / "ready").mkdir(parents=True)
        for file in ("published.json", "selection.jsonl", "ready/schedule.json"):
            (path / file).write_bytes(b"fixture")
    name = "a" * 64
    row = dict(arm="native", identity=name, sha256=hashlib.sha256(b"test").hexdigest())
    path = Path("native/pool/ready") / (name + ".npz")
    deferred = dict(arm="native", identity=name, reason="deferred_class_count")
    plan = dict(training=[row], validation=[], rejected=[deferred])
    (src / path).write_bytes(b"test")
    probe.stage(src, tmp_path / "ok", plan)
    assert capsys.readouterr().out.strip() == "stage=staging files=1/1"
    assert (tmp_path / "ok" / path).read_bytes() == b"test"
    (src / path).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="mismatch"):
        probe.stage(src, tmp_path / "fail", plan)


def test_balanced_replay_copies_only_the_inspected_candidate_prefix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scheduler = import_module("mixture367.mixture_schedule")
    src = tmp_path / "source"
    for arm in reference.ARMS:
        path = src / arm / "pool"
        (path / "ready").mkdir(parents=True)
        for file in ("published.json", "selection.jsonl", "ready/schedule.json"):
            (path / file).write_bytes(b"fixture")
    candidates = [
        dict(arm="native", identity=c * 64, sha256=hashlib.sha256(c.encode()).hexdigest())
        for c in "abcd"
    ]
    monkeypatch.setattr(scheduler, "read_pools", Mock(return_value=({}, {})))
    monkeypatch.setattr(scheduler, "monitor_candidates", Mock(return_value=candidates))
    plan = dict(
        training=[], validation=[], rejected=[], balanced_validation=[candidates[0], candidates[2]]
    )
    ready = Path("native/pool/ready")
    for c in "abc":
        (src / ready / (c * 64 + ".npz")).write_bytes(c.encode())
    probe.stage(src, tmp_path / "dst", plan)
    assert sorted(p.stem for p in (tmp_path / "dst" / ready).glob("*.npz")) == [
        c * 64 for c in "abc"
    ]
    assert plan["training"] == []
    with pytest.raises(ValueError, match="missing final"):
        probe.stage(
            src, tmp_path / "bad", dict(plan, balanced_validation=[dict(identity="f" * 64)])
        )
