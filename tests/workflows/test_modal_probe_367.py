"""Public #367 wrapper checks using generated receipts and an offline adapter."""

import hashlib
import importlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts"))
wrapper = importlib.import_module("mixture367.modal_probe")


def test_no_argument_dry_run_needs_no_client(capsys: pytest.CaptureFixture[str]) -> None:
    assert wrapper.main([]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["mode"] == "DRY_RUN"
    assert plan["environment"] == "r0-367"
    assert plan["gpu"] == "A100-80GB"
    assert set(plan["read_only"]) == {"r0-367-pool-native", "r0-tabarena-v01"}
    assert plan["commands"][0].startswith("python scripts/bench_a100_mfu.py --out ")
    assert plan["commands"][0].endswith(" --scale small")
    assert "pilot.operator_run(" in plan["commands"][1]
    assert "probe=True, batch=4, log_every=10, seconds=1800" in plan["commands"][1]
    assert float(plan["modeled_usd"]) < 2
    assert set(plan["extra_cpu_usd"]) == {"0", "8", "16"}


@pytest.mark.parametrize(
    ("arguments", "reason"),
    [
        (["--batch", "8"], "diagnostic"),
        (["--diagnostic-batch8"], "diagnostic"),
        (["--arm", "history"], "native"),
        (["--full-run", "--batch", "8", "--diagnostic-batch8"], "diagnostic"),
        (["--s2"], "S2"),
        (["--full-run", "--s2"], "S2"),
        (["--s2-sha256", "0" * 64], "S2"),
        (["--seconds", "0"], "seconds"),
        (["--full-run", "--seconds", "0"], "seconds"),
        (["--cores", "0"], "cores"),
    ],
)
def test_invalid_plan(arguments: list[str], reason: str) -> None:
    with pytest.raises(ValueError, match=reason):
        wrapper.main(arguments)


def test_diagnostic_has_separate_quote(capsys: pytest.CaptureFixture[str]) -> None:
    wrapper.main(["--batch", "8", "--diagnostic-batch8"])
    plan = json.loads(capsys.readouterr().out)
    assert plan["diagnostic_batch8_usd"] == plan["modeled_usd"]
    assert "batch=8" in plan["commands"][1]


def test_revised_split_is_excluded() -> None:
    with pytest.raises(SystemExit):
        wrapper.main(["--full-run", "--arm", "revised-split"])


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fixture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, arm: str = "native", seed: int = 36701
) -> list[str]:
    pool = tmp_path / "pool"
    (pool / "ready").mkdir(parents=True)
    (pool / "selection.jsonl").write_text("")
    schedule = json.dumps(dict(tasks=[0] * 10000, recipe="fixture", identity="one")).encode()
    (pool / "ready/schedule.json").write_bytes(schedule)
    pub = json.dumps(
        dict(
            version="pilot-367-schedule-v1",
            status="READY",
            arm=arm,
            seed=seed,
            window=32,
            tasks=10000,
            examples=10240000,
            schedule=digest(schedule),
            recipe="fixture",
            identity="one",
            ledger=digest(b""),
        )
    ).encode()
    (pool / "published.json").write_bytes(pub)
    pins = tmp_path / "pins.json"
    pins.write_text(json.dumps({arm: digest(pub) if seed == 36701 else "0" * 64}))
    audit = tmp_path / "result.json"
    audit.write_text(
        json.dumps(
            dict(
                status="PACKED",
                publication=digest(pub),
                arm=arm,
                widths={"8": 10000},
                launch_authorized=False,
            )
        )
    )
    monkeypatch.setattr(wrapper, "PINS", pins)
    monkeypatch.setattr(wrapper, "LEDGER", tmp_path / "ledger.jsonl")
    return [
        "--pool",
        str(pool),
        "--audit",
        str(audit),
        "--audit-sha256",
        digest(audit.read_bytes()),
        "--out",
        str(tmp_path / "receipt"),
        "--spent-usd",
        "0",
        "--execute-paid-run",
        "--arm",
        arm,
    ]


def approved() -> dict[str, object]:
    return dict(I_APPROVED_PAID_RUN="yes", MODAL_TOKEN_ID=object(), MODAL_TOKEN_SECRET=object())


@pytest.mark.parametrize("key", ["I_APPROVED_PAID_RUN", "MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET"])
def test_missing_scope_fails_locally(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, key: str
) -> None:
    args = fixture(tmp_path, monkeypatch)
    env = approved()
    del env[key]
    with pytest.raises(ValueError, match=key):
        wrapper.main(args, env=env, provider=object())
    assert not (tmp_path / "ledger.jsonl").exists()


@pytest.mark.parametrize(
    ("extra", "reason"),
    [
        (["--cores", "16"], "2 USD"),
        (["--full-run"], "I_APPROVED_ARM_RUNS"),
        (["--spent-usd", "64.9"], "65 USD"),
        (["--spent-usd", "NaN"], "spent-usd"),
        (["--spent-usd", "-1"], "spent-usd"),
    ],
)
def test_preflight_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, extra: list[str], reason: str
) -> None:
    args = fixture(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match=reason):
        wrapper.main(args + extra, env=approved(), provider=object())


@pytest.mark.parametrize(
    "path",
    ["pool/published.json", "result.json", "pool/selection.jsonl", "pool/ready/schedule.json"],
)
def test_changed_local_evidence_prevents_submission(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    args = fixture(tmp_path, monkeypatch)
    with (tmp_path / path).open("ab") as stream:
        stream.write(b" ")
    with pytest.raises(ValueError, match="digest|schedule|audit"):
        wrapper.main(args, env=approved(), provider=object())


class FakeProvider:
    def __init__(self) -> None:
        self.principal = "r0-367-run"
        self.submissions: list[str] = []

    def service_user(self) -> str:
        return self.principal

    def submit(self, plan: dict[str, object], audit: bytes, out: Path) -> None:
        assert json.loads(audit)["arm"] == plan["arm"]
        assert out.is_dir()
        self.submissions.append(str(plan["arm"]))


def test_personal_or_wrong_service_user_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    args = fixture(tmp_path, monkeypatch)
    client = FakeProvider()
    client.principal = "somebody-else"
    with pytest.raises(ValueError, match="service user"):
        wrapper.main(args, env=approved(), provider=client)
    assert not client.submissions


@pytest.mark.parametrize("arm", ["native", "history", "nine-wide", "equal-weight"])
def test_full_execution_is_pinned_and_budgeted_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, arm: str, capsys: pytest.CaptureFixture[str]
) -> None:
    args = fixture(tmp_path, monkeypatch, arm=arm) + ["--full-run"]
    env = dict(approved(), I_APPROVED_ARM_RUNS="yes")
    client = FakeProvider()
    assert wrapper.main(args, env=env, provider=client) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["updates"] == 2500
    assert len(plan["commands"]) == 1
    assert "probe=False, batch=4" in plan["commands"][0]
    assert plan["seed"] == 36701
    assert client.submissions == [arm]
    assert (tmp_path / "ledger.jsonl").is_file()
    with pytest.raises(ValueError, match="fresh"):
        wrapper.main(args, env=env, provider=client)
    assert client.submissions == [arm]


def test_s2_separate_approval_volume_and_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    args = fixture(tmp_path, monkeypatch, arm="history", seed=36702)
    pin = digest((tmp_path / "pool/published.json").read_bytes())
    args += ["--full-run", "--s2", "--s2-sha256", pin]
    env = dict(approved(), I_APPROVED_ARM_RUNS="yes")
    client = FakeProvider()
    with pytest.raises(ValueError, match="I_APPROVED_S2"):
        wrapper.main(args, env=env, provider=client)
    env["I_APPROVED_S2"] = "yes"
    with pytest.raises(ValueError, match="65 USD"):
        wrapper.main(args + ["--spent-usd", "64"], env=env, provider=client)
    assert wrapper.main(args, env=env, provider=client) == 0
    plan = json.loads(capsys.readouterr().out)
    assert "r0-367-pool-history-s2" in plan["read_only"]
    assert plan["seed"] == 36702
    assert plan["publication"] == pin
    assert client.submissions == ["history"]


def test_failed_attempt_retains_reservation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    args = fixture(tmp_path, monkeypatch) + ["--spent-usd", "62"]

    class Failed(FakeProvider):
        def submit(self, plan: dict[str, object], audit: bytes, out: Path) -> None:
            raise TimeoutError

    with pytest.raises(TimeoutError):
        wrapper.main(args, env=approved(), provider=Failed())
    client = FakeProvider()
    with pytest.raises(ValueError, match="65 USD"):
        wrapper.main(args + ["--out", str(tmp_path / "retry")], env=approved(), provider=client)
    assert not client.submissions


def test_token_info_is_checked_without_echo(capsys: pytest.CaptureFixture[str]) -> None:
    provider = importlib.import_module("mixture367.probe_provider")
    marker = digest(b"synthetic identity")
    text = f"Token: {marker}\nService User: r0-367-run (fixture)\n"
    assert provider.identify(text, marker) == "r0-367-run"
    for other in (
        text.replace("Service User:", "User:"),
        text.replace(marker, "other"),
        text + text,
    ):
        with pytest.raises(ValueError, match="service user"):
            provider.identify(other, marker)
    assert marker not in str(capsys.readouterr())


def test_read_back_verified_files(tmp_path: Path) -> None:
    provider = importlib.import_module("mixture367.probe_provider")
    files = {
        "measurement.json": b"{}",
        "consumption-0/events.jsonl": b"event",
        "training/attempts/a/trace.jsonl": b"step",
        "training/checkpoints/step-002500/tensors.npz": b"checkpoint",
    }

    class Evidence:
        def read_file(self, path: str) -> list[bytes]:
            assert path.startswith("fixture/")
            return [files[path.removeprefix("fixture/")]]

    manifest = {k: digest(v) for k, v in files.items()}
    provider.restore(Evidence(), "fixture", manifest, tmp_path)
    for name, value in files.items():
        assert (tmp_path / name).read_bytes() == value
    with pytest.raises(ValueError, match="digest"):
        provider.restore(Evidence(), "fixture", {"measurement.json": "0" * 64}, tmp_path / "bad")
    with pytest.raises(ValueError, match="unsafe"):
        provider.restore(Evidence(), "fixture", {"../escape": digest(b"")}, tmp_path)


def test_abbreviated_paid_flag_never_executes() -> None:
    with pytest.raises(SystemExit):
        wrapper.main(["--execute"], provider=object(), env={})


def test_s2_cannot_reuse_seed_one(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    args = fixture(tmp_path, monkeypatch)
    pin = digest((tmp_path / "pool/published.json").read_bytes())
    client = FakeProvider()
    env = dict(approved(), I_APPROVED_ARM_RUNS="yes", I_APPROVED_S2="yes")
    with pytest.raises(ValueError, match="seed"):
        wrapper.main(args + ["--full-run", "--s2", "--s2-sha256", pin], env=env, provider=client)
    assert not client.submissions


def test_new_digest_does_not_authorize_wrong_audit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    args = fixture(tmp_path, monkeypatch)
    report = tmp_path / "result.json"
    values = json.loads(report.read_bytes())
    values["arm"] = "equal-weight"
    report.write_text(json.dumps(values))
    with pytest.raises(ValueError, match="packing audit"):
        wrapper.main(
            args + ["--audit-sha256", digest(report.read_bytes())],
            env=approved(),
            provider=object(),
        )


def test_probe_bounds_benchmark_without_taking_training_time() -> None:
    plan = wrapper.plan_run(wrapper.arguments([]))
    assert "--eager" in plan["commands"][0].split()
    assert "--checkpoint" in plan["commands"][0].split()
    assert plan["benchmark_timeout"] == 180
    assert plan["timeout"] == 2100
    assert plan["timeout"] - plan["benchmark_timeout"] - plan["seconds"] == 120
    assert wrapper.plan_run(wrapper.arguments(["--full-run"]))["benchmark_timeout"] is None


def test_stalled_benchmark_keeps_partial_results_and_trains(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import shlex
    import time

    provider = importlib.import_module("mixture367.probe_provider")
    partial = tmp_path / "mfu.jsonl"
    marker = tmp_path / "training"
    benchmark = (
        f"import time; from pathlib import Path; Path({str(partial)!r}).write_text('{{}}'); "
        "time.sleep(30)"
    )
    lines = [
        shlex.join([sys.executable, "-c", benchmark]),
        shlex.join([sys.executable, "-c", f"open({str(marker)!r}, 'a').write('trained')"]),
    ]
    provider.run_stages(lines, time.monotonic() + 1)
    assert marker.read_text() == "trained"
    assert partial.read_text() == "{}"
    logs = capsys.readouterr().out.splitlines()
    assert logs.index("stage=benchmark timeout") < logs.index("stage=training start")
    assert "stage=benchmark complete" not in logs


def test_benchmark_handoff_and_errors(tmp_path: Path) -> None:
    import shlex
    import subprocess
    import time

    provider = importlib.import_module("mixture367.probe_provider")
    marker = tmp_path / "order"
    lines = [
        shlex.join([sys.executable, "-c", f"open({str(marker)!r}, 'a').write('{stage}')"])
        for stage in ("benchmark", "training")
    ]
    provider.run_stages(lines, time.monotonic() - 1)
    assert marker.read_text() == "training"
    provider.run_stages(lines, time.monotonic() + 10)
    assert marker.read_text() == "trainingbenchmarktraining"
    provider.run_stages(lines[1:], None)
    failure = shlex.join([sys.executable, "-c", "raise SystemExit(1)"])
    with pytest.raises(subprocess.CalledProcessError):
        provider.run_stages([failure, lines[1]], time.monotonic() + 10)
    with pytest.raises(subprocess.CalledProcessError):
        provider.run_stages([lines[0], failure], time.monotonic() - 1)
    assert marker.read_text() == "trainingbenchmarktrainingtraining"


def test_probe_stops_escalating_after_oom(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from unittest.mock import patch

    import torch

    bench = importlib.import_module("bench_a100_mfu")
    out = tmp_path / "mfu.jsonl"
    monkeypatch.setattr(sys, "argv", ["bench", "--out", str(out), "--checkpoint", "--eager"])
    with (
        patch.object(torch.cuda, "is_available", return_value=True),
        patch.object(torch.cuda, "get_device_name", return_value="A100"),
        patch.object(torch.cuda, "empty_cache"),
        patch.object(torch.cuda, "max_memory_allocated", return_value=78 * 2**30),
        patch.object(bench, "probe", side_effect=torch.cuda.OutOfMemoryError) as probe,
    ):
        bench.main()
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [(r["rows"], r["batch"], r["status"]) for r in rows] == [
        (4096, 4, "OOM"),
        (1024, 4, "OOM"),
    ]
    assert probe.call_count == 2


@pytest.mark.parametrize("kind", ["pilot", "short", "segmented"])
def test_deadline_recovers_same_call_and_restores_evidence(tmp_path: Path, kind: str) -> None:
    from unittest.mock import MagicMock, patch

    class Disconnected(Exception):
        pass

    provider = importlib.import_module("mixture367.probe_provider")
    plan = wrapper.plan_run(wrapper.arguments(["--full-run"]))
    plan.update(evidence_key="fixture", read_only={})
    if kind != "pilot":
        plan["app"] = "r0-367-tabicl-probe"
    if kind == "segmented":
        plan["segment"] = dict(start_step=0, end_step=2500, total_steps=10000)
    modal = MagicMock()
    modal.exception.ConnectionError = Disconnected
    app = modal.App.return_value
    app.app_id = "ap-test"
    run = app.function.return_value.return_value
    run.remote.side_effect = Disconnected("Deadline exceeded")
    call = run.spawn.return_value
    call.object_id = "fc-test"
    payload = b'{"status":"COMPLETED"}'
    manifest = {"measurement.json": digest(payload)}
    modal.Volume.from_name.return_value.read_file.return_value = [payload]

    def poll(*, timeout: float) -> dict[str, str]:
        assert 0 < timeout <= 20
        assert json.loads((tmp_path / "call.json").read_text())["call_id"] == "fc-test"
        if call.get.call_count == 1:
            raise TimeoutError
        if call.get.call_count == 2:
            raise Disconnected("Deadline exceeded")
        return manifest

    call.get.side_effect = poll
    with (
        patch.dict(sys.modules, {"modal": modal}),
        patch.object(provider, "_image"),
        patch.object(provider.time, "sleep"),
    ):
        provider.submit(plan, b"audit", tmp_path)
    run.remote.assert_not_called()
    app.run.assert_called_once_with(environment_name="r0-367", detach=kind == "segmented")
    run.spawn.assert_called_once()
    assert call.get.call_count == 3
    assert app.function.call_args.kwargs["retries"] == 0
    assert (tmp_path / "measurement.json").read_bytes() == payload


def test_result_wait_stops_on_worker_errors_or_local_deadline() -> None:
    from unittest.mock import Mock, patch

    provider = importlib.import_module("mixture367.probe_provider")
    call = Mock(object_id="fc-offline")
    with patch.object(provider, "time") as clock:
        clock.monotonic.return_value = 0
        for error in (ValueError("worker"), TimeoutError("worker")):
            call.get.side_effect = error
            with pytest.raises(type(error), match="worker"):
                provider.wait_for_result(call, ConnectionError, 100)
        clock.sleep.assert_not_called()
        call.get.reset_mock()
        call.get.side_effect = ConnectionError("Deadline exceeded")
        clock.monotonic.side_effect = [0, 0, 1, 1, 2]
        with pytest.raises(TimeoutError, match="fc-offline"):
            provider.wait_for_result(call, ConnectionError, 2)
        assert call.get.call_count == 2
        assert [c.args[0] for c in clock.sleep.call_args_list] == [1, 1]


def test_worker_pins_existing_triton_fusion_default(tmp_path: Path) -> None:
    from unittest.mock import MagicMock

    provider = importlib.import_module("mixture367.probe_provider")
    modal = MagicMock()
    image = (
        modal.Image.debian_slim.return_value.apt_install.return_value.uv_pip_install.return_value
    )
    provider._image(modal, tmp_path / "source.tar")
    assert image.env.call_args.args[0]["TRITON_DEFAULT_FP_FUSION"] == "1"
