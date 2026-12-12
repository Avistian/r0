"""Training command uses the public bounded runner and reports actual disposition."""

import json
from io import StringIO
from pathlib import Path

import pytest

from r0.modules.cli import run


def test_train_command_writes_inspectable_progress(tmp_path: Path) -> None:
    config = tmp_path / "train.json"
    config.write_text(
        json.dumps(
            {
                "version": 1,
                "mode": "train",
                "training": {
                    "seed": 32,
                    "max_steps": 2,
                    "max_wall_minutes": 1,
                    "tracking": "disabled",
                },
            }
        )
    )
    stdout, stderr = StringIO(), StringIO()
    run(
        ["train", "--config", str(config), "--out", str(tmp_path / "out")],
        stdout=stdout,
        stderr=stderr,
    )
    assert "train step=2/2" in stderr.getvalue()
    report = json.loads(stdout.getvalue())
    assert report["steps"] == 2
    assert report["budget"]["seconds"] >= report["supervision"]["seconds"]


def test_resume_can_start_after_the_previous_workers_lease_expired(tmp_path: Path) -> None:
    import time

    from r0.modules.cli import train_document
    from r0.modules.training import Trainer, TrainingConfig

    out = tmp_path / "run"
    trainer = Trainer(TrainingConfig(max_steps=4, tracking="disabled"), out)
    checkpoint = trainer.checkpoint()
    ledger_path = out / "budget.json"
    ledger = json.loads(ledger_path.read_text())
    ledger.update(active_since=time.time() - 3600, reserved_seconds=5.0, owner_token="old-worker")
    ledger_path.write_text(json.dumps(ledger))
    config = tmp_path / "resume.json"
    config.write_text(
        json.dumps(
            {
                "version": 1,
                "mode": "train",
                "training": {"max_steps": 4, "max_wall_minutes": 5, "tracking": "disabled"},
            }
        )
    )
    report = train_document(config, out, checkpoint)
    assert report["status"] == "PASS"
    assert report["steps"] == 4
    assert report["budget"]["unknown_seconds_charged"] == 5.0


def test_cuda_unavailable_reason_reaches_notebook_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from r0.modules.cli import train_document

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    config = tmp_path / "cuda.json"
    config.write_text(
        json.dumps(
            {
                "version": 1,
                "mode": "train",
                "training": {"device": "cuda", "max_steps": 1, "tracking": "disabled"},
            }
        )
    )
    out = tmp_path / "out"
    report = train_document(config, out)
    assert report["status"] == "FAIL"
    assert "CUDA requested but unavailable" in report["reason"]
    assert report["supervision"]["returncode"] == 1
    assert "CUDA requested but unavailable" in next(out.glob("worker-*.log")).read_text()
    assert not (out / "checkpoints").exists()


def test_periodic_progress_is_flushed_and_kept_out_of_json(tmp_path: Path) -> None:
    config = tmp_path / "job.toml"
    config.write_text(
        'version=1\nmode="train"\n[training]\ntracking="disabled"\nmax_steps=5\nlog_every=2\n'
    )
    stdout, stderr = StringIO(), StringIO()
    out = tmp_path / "training"
    run(["train", "--config", str(config), "--out", str(out)], stdout=stdout, stderr=stderr)
    lines = stderr.getvalue().splitlines()
    assert [line.split()[1] for line in lines] == ["step=2/5", "step=4/5", "step=5/5"]
    assert all("loss=" in line and "tasks/s=" in line and "lr=" in line for line in lines)
    assert all(line in next(out.glob("worker-*.log")).read_text() for line in lines)
    assert json.loads(stdout.getvalue())["steps"] == 5
