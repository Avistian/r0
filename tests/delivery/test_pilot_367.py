"""Public CPU replay of the prepared pilot boundary, including rotation and restart."""

import hashlib
import json
import runpy
from pathlib import Path
from typing import Any

import pytest

from r0.modules import delivery as d
from r0.modules import training as t
from r0.modules.episodes import Episode, Feature, Row


def api() -> dict[str, Any]:
    return runpy.run_path(str(Path(__file__).parents[2] / "scripts/mixture367/pilot.py"))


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
    for record in restarted["checkpoints"]:
        state = t.load_checkpoint(Path(record["path"]))
        assert state["steps"] == record["step"]
        assert state["source"]["cursor"] == 2 * record["step"]
    assert [r["step"] for r in restarted["checkpoints"]] == [1, 2, 3, 4]


def test_pilot_fixed_optimizer_and_screen_checkpoint_cadence() -> None:
    config = api()["settings"](36701, probe=False, seconds=1000, memory_gib=12)
    assert config.model.max_features == 512
    assert config.model.cell_width == 64
    assert config.learning_rate_schedule == "linear-cooldown"
    assert (config.learning_rate, config.weight_decay, config.clip_norm) == (0.001, 0.01, 1.0)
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
    assert [r["step"] for r in final["checkpoints"]] == [1, 2, 3, 4]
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
