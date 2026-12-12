import json
from io import StringIO
from pathlib import Path

from r0.modules.cli import run
from r0.modules.training import Trainer, TrainingConfig


def test_dev_eval_scores_all_three_tasks_from_completed_checkpoint(tmp_path: Path) -> None:
    trainer = Trainer(TrainingConfig(tracking="disabled"), tmp_path / "train")
    checkpoint = trainer.checkpoint()
    out = tmp_path / "dev"
    stdout = StringIO()
    run(
        ["eval", "--suite", "dev", "--checkpoint", str(checkpoint), "--out", str(out)],
        stdout=stdout,
        stderr=StringIO(),
    )
    assert "rmse" in stdout.getvalue()
    for task in ("regression", "binary", "multiclass"):
        record = json.loads((out / f"{task}.json").read_bytes())
        assert len(record["evidence"]["predictions"]) == 4
        assert record["evidence"]["protocol"]["task"] == task
