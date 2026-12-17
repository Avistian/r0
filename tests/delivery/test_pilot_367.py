"""Public CPU replay of the prepared pilot boundary, including rotation and restart."""

import hashlib
import importlib
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from r0.modules import delivery as d
from r0.modules import training as t
from r0.modules.episodes import Episode, Feature, Row

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts"))


def api() -> dict[str, Any]:
    return vars(importlib.import_module("mixture367.pilot"))


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fixture(root: Path) -> str:
    ready = root / "ready"
    ready.mkdir(parents=True)
    tasks: list[dict[str, Any]] = []
    for i in range(8):
        key = f"{i:064x}"
        path = ready / f"{key}.npz"
        episode = Episode(
            key,
            key,
            "regression",
            (Feature("x", "continuous"),),
            (Row("a", (1.0,)), Row("b", (2.0,))),
            (1.0, 2.0),
            (Row("c", (float(i),)),),
            (3.0,),
            (),
            None,
        )
        d.write_episode(path, episode, available_bytes=2**20)
        tasks.append(
            dict(identity=key, stratum="linear", sha256=sha(path), size=path.stat().st_size)
        )
    data = dict(recipe="a" * 64, tasks=tasks)
    key = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
    schedule = ready / "schedule.json"
    schedule.write_text(json.dumps(dict(data, identity=key)))
    ledger = root / "selection.jsonl"
    ledger.write_text("".join(json.dumps(row) + "\n" for row in tasks))
    publish = root / "published.json"
    publish.write_text(
        json.dumps(
            dict(
                version="pilot-367-schedule-v1",
                status="READY",
                seed=36701,
                arm="native",
                recipe=data["recipe"],
                ledger=sha(ledger),
                identity=key,
                schedule=sha(schedule),
                cap=2**20,
                window=32,
                tasks=8,
                examples=8,
            )
        )
    )
    return sha(publish)


def test_pilot_rejects_small_schedule_for_screen_and_replays_cpu_fixture(tmp_path: Path) -> None:
    root = tmp_path / "pool"
    pin = fixture(root)
    pilot = api()
    with pytest.raises(ValueError, match="exposure"):
        pilot["validate"](root, pin)
    with pytest.raises(ValueError, match="digest"):
        pilot["validate"](root, "0" * 64)
    first = pilot["exercise"](root, pin, tmp_path / "first")
    restarted = pilot["exercise"](root, pin, tmp_path / "second", restart=True)
    assert first["weights"] == restarted["weights"]
    assert first["tasks"] == restarted["tasks"] == 8
    assert first["examples"] == restarted["examples"] == 8
    assert first["status"] == "FIXTURE_ONLY"
    from r0.modules import model

    for record in restarted["checkpoints"]:
        state = t.load_checkpoint(Path(record["path"]))
        assert state["steps"] == record["step"]
        assert state["source"]["cursor"] == 2 * record["step"]
        if record["step"] == 0:
            import torch

            assert state["run_id"] == restarted["run_id"]
            assert state["tasks"] == state["examples"] == 0
            initial = model.TinyLearner(
                model.LearnerConfig(), rng=torch.Generator().manual_seed(36701)
            )
            torch.testing.assert_close(state["model"], initial.state_dict(), rtol=0, atol=0)
            assert not state["optimizer"]["state"]
    assert [r["step"] for r in restarted["checkpoints"]] == [0, 1, 2, 3, 4]


def test_pilot_fixed_optimizer_and_screen_checkpoint_cadence() -> None:
    config = api()["settings"](36701, probe=False, seconds=1000, memory_gib=12)
    assert config.model.max_features == 512
    assert config.model.cell_width == 64
    assert config.learning_rate_schedule == "warmup-cosine"
    assert config.model.context_readout
    assert config.warmup_updates == 125
    assert config.rate_for_update(1) < config.rate_for_update(125)
    assert (config.learning_rate, config.weight_decay, config.clip_norm) == (0.0003, 0.01, 1.0)
    assert list(range(config.checkpoint_steps, config.max_steps + 1, config.checkpoint_steps)) == [
        625,
        1250,
        1875,
        2500,
    ]
    assert api()["settings"](36701, probe=True, seconds=60, memory_gib=12).max_steps == 200
    with pytest.raises(ValueError, match="seed"):
        api()["settings"](0, probe=True, seconds=60, memory_gib=12)


def test_e0_blind_query_targets_and_exact_coin_control() -> None:
    result = api()["controls"]()
    assert result["posterior"] == pytest.approx((0.75, 0.25))
    assert result["query_mutation_delta"] == 0
    assert result["query_order_delta"] < 1e-6
    assert result["context_mutation_delta"] > 0
    assert result["exact_brier"] == pytest.approx(0.625)


def test_mixed_probe_counts_unequal_widths_and_heads(tmp_path: Path) -> None:
    script = api()
    config = script["settings"](36701, probe=True, seconds=1000, memory_gib=12)
    ledger = tmp_path / "selection.jsonl"
    rows = [
        dict(slot=1, active=32, task_type="binary"),
        dict(slot=0, active=16, task_type="regression"),
        dict(slot=None),
    ]
    ledger.write_text("".join(json.dumps(row) + "\n" for row in rows))
    counts = script["forward_work"](ledger, config.model, 2)
    assert counts[1] > counts[0] > 0
    ledger.write_text(json.dumps(rows[0]))
    with pytest.raises(ValueError, match="slot"):
        script["forward_work"](ledger, config.model, 2)


def test_pilot_progress_is_visible_without_hosted_tracking(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pilot = api()
    config = pilot["settings"](
        36701, probe=False, seconds=1000, memory_gib=12, entity="owner", log_every=2
    )
    assert (config.tracking, config.entity, config.project) == ("offline", "owner", "r0")
    assert config.log_every == 2
    for arm in pilot["ARMS"]:
        root = tmp_path / arm
        fixture(root)
        receipt = root / "published.json"
        data = json.loads(receipt.read_text())
        data["arm"] = arm
        receipt.write_text(json.dumps(data))
        result = pilot["exercise"](
            root, sha(receipt), tmp_path / (arm + "-out"), restart=True, log_every=2
        )
        logs = capsys.readouterr().err.splitlines()
        lines = [line for line in logs if "pilot_progress" in line]
        assert len(lines) == 2
        for line, step in zip(lines, (2, 4), strict=True):
            assert f"arm={arm} seed=36701" in line
            assert f"step={step}/4" in line
            assert "loss=" in line
            assert "grad=" in line
            assert "tables/s=" in line
        assert len(set(result["attempts"])) == 2
        assert result["tracking"] == "disabled"


def test_external_resume_uses_pinned_pool_and_budget(tmp_path: Path) -> None:
    root = tmp_path / "pool"
    pin = fixture(root)
    pilot = api()
    out = tmp_path / "interrupted"
    exercise = pilot["exercise"]
    first = exercise(root, pin, out, stop_after=2)
    assert first["status"] == "INCOMPLETE"
    resume = first["resume_sha256"]
    with pytest.raises(ValueError, match="resume digest"):
        exercise(root, pin, out, resume_sha256="0" * 64)
    receipt = root / "published.json"
    original = receipt.read_bytes()
    receipt.write_text(json.dumps(dict(json.loads(original), arm="history")))
    with pytest.raises(ValueError, match="resume identity"):
        exercise(root, sha(receipt), out, resume_sha256=resume)
    receipt.write_bytes(original)
    with pytest.raises(ValueError, match="resume identity"):
        exercise(root, pin, out, resume_sha256=resume, log_every=1)
    final = exercise(root, pin, out, resume_sha256=resume)
    uninterrupted = exercise(root, pin, tmp_path / "baseline")
    assert final["weights"] == uninterrupted["weights"]
    assert final["run_id"] == first["run_id"]
    assert len(set(final["attempts"])) == 2
    assert final["consumption_sha256"] == [
        sha(out / f"consumption-{i}/events.jsonl") for i in range(2)
    ]
    assert final["trace_sha256"] == [
        sha(out / "training/attempts" / a / "trace.jsonl") for a in final["attempts"]
    ]
    assert final["optimizer"] == "AdamW"
    assert final["precision"] == "fp32"
    assert [r["step"] for r in final["checkpoints"]] == [0, 1, 2, 3, 4]
    assert final["tasks"] == final["examples"] == 8
    assert json.loads((out / "training/budget.json").read_text())["updates"] == 4
    with pytest.raises(ValueError, match="resume digest"):
        exercise(root, pin, out, resume_sha256=resume)


def test_measured_stage_a_needs_a_compatible_trainer() -> None:
    options = dict(probe=False, seconds=1000, memory_gib=80, stage_a_peak_gib=60)
    if "stage_a_peak_gib" not in t.TrainingConfig.__dataclass_fields__:
        with pytest.raises(ValueError, match="Stage A"):
            api()["settings"](36701, **options)
    else:
        config = api()["settings"](36701, **options)
        assert config.stage == "A"
        assert config.stage_a_peak_gib == 60


def test_stage_a_rechecks_runtime_memory_before_publishing() -> None:
    check = api()["check_peak"]
    check(None, 70)
    check(64, 70)
    check(61, 63.9)
    with pytest.raises(RuntimeError, match="64 GiB"):
        check(61, 64)


def test_pilot_times_startup_and_restarts_separately(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = tmp_path / "pool"
    pin = fixture(root)
    out = tmp_path / "experiment"
    exercise = api()["exercise"]
    first = exercise(root, pin, out, stop_after=2)
    setup = first["startup"]
    assert len(setup) == 1
    assert setup[0]["open_seconds"] > 0
    assert setup[0]["setup_seconds"] >= setup[0]["open_seconds"]
    final = exercise(root, pin, out, resume_sha256=first["resume_sha256"])
    assert len(final["startup"]) == 2
    assert final["startup"][:1] == setup
    assert [r["attempt"] for r in final["startup"]] == final["attempts"]
    assert final["setup_seconds"] == sum(s["setup_seconds"] for s in final["startup"])
    assert final["tables_per_second"] == final["tasks"] / final["seconds"]
    lines = capsys.readouterr().err.splitlines()
    updates = [s for s in lines if s.startswith("stage=training first_update seconds=")]
    assert len(updates) == 1
    assert float(updates[0].split("seconds=")[1]) >= 0
    initial = [s for s in lines if s.startswith("pilot_initial_checkpoint ")]
    assert len(initial) == 1
    assert (
        lines.index(initial[0])
        < lines.index(updates[0])
        < next(i for i, s in enumerate(lines) if s.startswith("pilot_checkpoint"))
    )
    markers = [s.split()[0] for s in lines if s.startswith(("pilot_open ", "pilot_start "))]
    assert markers == ["pilot_open", "pilot_start"] * 2
    assert all("open_seconds=" in s for s in lines if s.startswith("pilot_start "))
    assert all("tables=8" in s for s in lines if s.startswith("pilot_open "))


def test_corrupt_pilot_rejects_bad_first_payload_on_read(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = tmp_path / "pool"
    pin = fixture(root)
    (root / "ready" / f"{0:064x}.npz").write_bytes(b"bad")
    with pytest.raises(ValueError, match="payload mismatch"):
        api()["exercise"](root, pin, tmp_path / "experiment")
    logs = capsys.readouterr().err
    assert "pilot_open arm=native seed=36701" in logs
    assert "pilot_start " in logs
    assert "stage=verification" not in logs
    assert "first_update" not in logs


def test_pilot_final_log_includes_mfu_wait_and_startup(capsys: pytest.CaptureFixture[str]) -> None:
    result = dict(
        arm="native",
        seed=36701,
        steps=200,
        batch_datasets=4,
        setup_seconds=12.5,
        seconds=8,
        tables_per_second=100,
        wait_fraction=0.02,
        peak_gib=41,
        training_tflops=93.6,
        mfu=0.3,
        max_active=64,
        above_256=0,
        at_512=0,
    )
    api()["report_measurement"](result)
    line = capsys.readouterr().err
    assert "pilot_measurement arm=native seed=36701 steps=200 batch=4" in line
    assert "setup_seconds=12.500 training_seconds=8.000" in line
    assert "tables/s=100.000 wait_fraction=0.02000" in line
    assert "max_active=64 above_256=0 at_512=0" in line
    assert "peak_gib=41.000 training_tflops=93.600 mfu=0.30000" in line
    api()["report_measurement"](dict(result, setup_seconds=None))
    assert "setup_seconds=unknown" in capsys.readouterr().err


def test_mixed_width_demand_inverts_the_reported_mfu() -> None:
    metrics = importlib.import_module("mixture367.pilot_metrics")
    scenario = metrics.demand([100_000_000_000, 300_000_000_000])
    assert scenario["tables_s_at_30"] == pytest.approx(156)
    assert scenario["tables_s_at_50"] == pytest.approx(260)
    assert scenario["mfu_at_3"] == pytest.approx(3 * 3 * 0.2 / 312)
    with pytest.raises(ValueError, match="work"):
        metrics.demand([])


def test_resume_before_startup_tracking_preserves_unknown_setup(tmp_path: Path) -> None:
    root = tmp_path / "pool"
    pin = fixture(root)
    out = tmp_path / "legacy"
    exercise = api()["exercise"]
    exercise(root, pin, out, stop_after=2)
    receipt = out / "resume.json"
    old = json.loads(receipt.read_bytes())
    del old["startup"]
    receipt.write_text(json.dumps(old, sort_keys=True))
    final = exercise(root, pin, out, resume_sha256=sha(receipt))
    assert final["setup_seconds"] is None
    assert len(final["attempts"]) == 2
    assert [s["attempt"] for s in final["startup"]] == final["attempts"][1:]


def test_probe_distinguishes_configured_width_from_consumed_width(tmp_path: Path) -> None:
    metrics = importlib.import_module("mixture367.pilot_metrics")
    config = api()["settings"](36701, probe=True, seconds=1000, memory_gib=12)
    path = tmp_path / "selection.jsonl"
    rows = [
        dict(slot=1, active=512, task_type="regression"),
        dict(slot=None, active=512),
        dict(slot=0, active=64, task_type="multiclass"),
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    work, widths = metrics.scheduled_work(path, config.model, 1)
    assert work == api()["forward_work"](path, config.model, 1)
    assert widths == {"max_active": 64, "above_256": 0, "at_512": 0}
    assert metrics.scheduled_work(path, config.model, 2)[1] == {
        "max_active": 512,
        "above_256": 1,
        "at_512": 1,
    }
    with pytest.raises(ValueError, match="missing"):
        metrics.scheduled_work(path, config.model, 3)


@pytest.mark.parametrize("probe", [True, False])
def test_cuda_pilot_compile_policy(
    probe: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from unittest.mock import patch

    import torch

    from r0.modules.model import TinyLearner

    config = api()["settings"](36701, probe=probe, seconds=1800, memory_gib=16)
    assert config.max_steps == (200 if probe else 2500)
    assert config.max_wall_seconds == 1800

    # Keep weights on CPU and intercept the actual compile boundary.
    def keep_on_cpu(learner: TinyLearner, device: str) -> TinyLearner:
        assert device == "cuda"
        return learner

    monkeypatch.setattr(TinyLearner, "to", keep_on_cpu)

    with patch.object(torch, "compile") as compile_call:
        t.Trainer(config, tmp_path)
    compile_call.assert_not_called()
    assert config.compile_fallback == "eager"
    assert config.max_memory_gib == 16
    assert "stage=training eager" in capsys.readouterr().err


def test_training_open_skips_directory_and_payload_scan(tmp_path: Path) -> None:
    from unittest.mock import patch

    root = tmp_path / "pool"
    pin = fixture(root)
    pilot = api()
    packet = pilot["validate"](root, pin, fixture=True)
    read = Path.read_bytes

    def metadata_only(path: Path) -> bytes:
        assert path.suffix != ".npz"
        return read(path)

    with (
        patch.object(Path, "iterdir", side_effect=AssertionError("unexpected listing")),
        patch.object(Path, "read_bytes", metadata_only),
    ):
        source = pilot["open_source"](root, packet, tmp_path / "events", 2, 8)
    try:
        assert [e.episode_id for e in source.next_batch()] == [f"{i:064x}" for i in range(2)]
    finally:
        source.close()


def test_slow_first_update_reports_memory_then_actual_loss(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from threading import Event
    from types import SimpleNamespace
    from unittest.mock import Mock, patch

    import torch

    metrics = importlib.import_module("mixture367.pilot_metrics")
    heartbeat = Event()
    emitted = metrics.emit

    def observe(line: str) -> None:
        emitted(line)
        if "heartbeat" in line:
            heartbeat.set()

    def slow_step() -> SimpleNamespace:
        assert heartbeat.wait(3)
        return SimpleNamespace(
            overall_loss=0.875, gradient_norm=1.5, learning_rate=0.001, tasks=4, task_ids=range(4)
        )

    trainer = Mock()
    trainer.step.side_effect = slow_step
    config = SimpleNamespace(device="cuda", log_every=10, max_steps=20, max_memory_gib=16)
    with (
        patch.object(metrics, "emit", observe),
        patch.object(t, "memory_bytes", return_value=5 * 2**30),
        patch.object(torch.cuda, "memory_allocated", return_value=2**30),
        patch.object(torch.cuda, "memory_reserved", return_value=3 * 2**30),
        patch.object(torch.cuda, "max_memory_allocated", return_value=2 * 2**30),
        patch.object(torch.cuda, "synchronize"),
    ):
        monitor = metrics.LiveUpdates(config, interval=0.01)
        try:
            monitor.update(trainer, 1)
            monitor.update(trainer, 2)
        finally:
            monitor.close()
    trainer.step.assert_called_once()
    trainer.advance.assert_called_once()
    logs = capsys.readouterr().err.splitlines()
    assert "peak_gib=2.000" in logs[0]
    assert "loss=pending" in logs[0]
    assert "host_rss_gib=5.000 host_limit_gib=16" in logs[0]
    report = next(line for line in logs if "loss=0.875" in line)
    for field in ("step=1/20", "grad=1.5", "lr=0.001", "tables/s=", "peak_gib=2.000"):
        assert field in report
    assert not monitor.thread.is_alive()
