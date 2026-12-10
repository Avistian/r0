"""A bounded invocation saves a reusable checkpoint and inspectable report."""

import json
from pathlib import Path

from r0.modules.training import TrainingConfig, run_training


def test_training_run_saves_final_progress_and_report(tmp_path: Path) -> None:
    report = run_training(TrainingConfig(max_steps=2, tracking="disabled"), tmp_path)
    assert report["status"] == "PASS"
    assert report["steps"] == 2
    assert report["learning_acceptance"] == "NOT_RUN"
    assert Path(report["checkpoint"]).is_dir()
    saved = json.loads((tmp_path / "report.json").read_text())
    assert saved["tasks"] == 6
    assert (tmp_path / "report.html").is_file()
