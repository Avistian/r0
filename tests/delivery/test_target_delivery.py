import json
from pathlib import Path

from r0.modules.delivery import Manifest, TaskSpec, run_delivery_case, run_delivery_experiment
from r0.modules.generation import RunRequest
from r0.modules.model import LearnerConfig
from r0.modules.priors import LinearRecipe
from r0.modules.training import TrainingConfig


def target() -> tuple[Manifest, TrainingConfig]:
    recipe = LinearRecipe(rows=16, context_rows=8, features=1, signal_features=1, active_features=1)
    manifest = Manifest(
        tuple(
            TaskSpec(
                "linear",
                RunRequest(recipe, seed=33, start=i, count=1, max_seconds=10, max_bytes=1000000),
            )
            for i in range(4)
        )
    )
    config = TrainingConfig(
        max_wall_seconds=60, tracking="disabled", model=LearnerConfig(max_queries=8)
    )
    return manifest, config


def test_matched_delivery_modes_preserve_batched_updates(tmp_path: Path) -> None:
    manifest, config = target()
    traces: list[list[list[str]]] = []
    for mode in ("stream", "saved", "cache"):
        out = tmp_path / mode
        report = run_delivery_case(manifest, config, out, passes=2, mode=mode, batch_datasets=2)
        assert report["status"] == "COMPLETED"
        assert report["accounting_reconciled"]
        assert report["exposures"] == 8
        assert report["consumed_targets"] == 64
        assert report["matched_workload"]["1"]["exposures"] == 4
        events = [json.loads(line) for line in (out / "events.jsonl").read_text().splitlines()]
        updates = [e for e in events if e["event"] == "update"]
        assert len(updates) == 4
        assert all(len(e["task_ids"]) == 2 for e in updates)
        traces.append([e["task_ids"] for e in updates])
        assert report["data_wait_seconds"] == sum(
            e["wait_seconds"] for e in events if e["event"] == "batch_consumed"
        )
    assert traces[0] == traces[1] == traces[2]


def test_target_experiment_retains_declared_workload_and_limits(tmp_path: Path) -> None:
    from dataclasses import asdict

    manifest, config = target()
    out = tmp_path / "target"
    result = run_delivery_experiment(
        out,
        max_seconds=1,
        repetitions=1,
        manifest=manifest,
        training_config=config,
        batch_datasets=2,
        storage_bytes=12345678,
    )
    assert result["status"] == "INCOMPLETE"
    assert json.loads((out / "manifest.json").read_text()) == manifest.document()
    env = json.loads((out / "environment.json").read_text())
    assert env["training"] == asdict(config)
    assert env["batch_datasets"] == 2
    assert env["storage_bytes"] == 12345678
    worker = json.loads(next(out.glob("*/input.json")).read_text())
    assert worker["manifest"] == manifest.document()
    assert worker["delivery"]["batch_datasets"] == 2
    assert worker["delivery"]["storage_bytes"] == 12345678
    assert worker["delivery"]["cache_bytes"] == 12345678


def test_batched_recovery_changes_workers_without_changing_training(tmp_path: Path) -> None:
    from r0.modules.delivery import verify_delivery_recovery

    manifest, config = target()
    report = verify_delivery_recovery(
        manifest, config, tmp_path, batch_datasets=2, storage_bytes=12345678
    )
    assert report["status"] == "PASS"
    assert report["logical_restart_updates"] == 2
    assert report["physical_restart_updates"] == 3
    assert report["physical_optimizer_updates"] == 5
    assert len(report["rollback_repeated_task_ids"]) == 2


def test_target_experiment_requires_a_recoverable_complete_batch_schedule(tmp_path: Path) -> None:
    import pytest

    manifest, config = target()
    for batch in (3, 4):
        with pytest.raises(ValueError, match="complete|two updates"):
            run_delivery_experiment(
                tmp_path / str(batch),
                manifest=manifest,
                training_config=config,
                batch_datasets=batch,
            )
        assert not (tmp_path / str(batch)).exists()


def test_recovery_requires_an_update_to_roll_back(tmp_path: Path) -> None:
    import pytest

    from r0.modules.delivery import verify_delivery_recovery

    manifest, config = target()
    with pytest.raises(ValueError, match="two updates"):
        verify_delivery_recovery(manifest, config, tmp_path, batch_datasets=4)


def test_target_cli_rejects_conflicting_device_before_allocating(tmp_path: Path) -> None:
    import subprocess
    import sys
    from dataclasses import asdict

    manifest, config = target()
    document = tmp_path / "run.json"
    document.write_text(
        json.dumps(
            {
                "manifest": manifest.document(),
                "training": asdict(config),
                "batch_datasets": 2,
                "storage_bytes": 12345678,
            }
        )
    )
    out = tmp_path / "result"
    result = subprocess.run(
        [
            sys.executable,
            "scripts/delivery_benchmark.py",
            "--target-run",
            str(document),
            "--device",
            "cuda",
            "--out",
            str(out),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2
    assert "conflicts" in result.stderr
    assert not out.exists()
