"""Tracking outages cannot erase authoritative training records."""

import json
from pathlib import Path

from r0.modules.training import Trainer, TrainingConfig


class UnavailableTracking:
    def log(self, data: dict[str, object], *, step: int) -> None:
        raise OSError("tracking unavailable")

    def finish(self) -> None:
        raise OSError("tracking unavailable")


def test_tracking_failure_keeps_local_steps_and_progress(tmp_path: Path) -> None:
    trainer = Trainer(
        TrainingConfig(max_steps=10, tracking="disabled"),
        tmp_path,
        tracking_sink=UnavailableTracking(),
    )
    for _ in range(10):
        trainer.step()
    trainer.finish()
    records = [json.loads(line) for line in trainer.trace_path.read_text().splitlines()]
    steps = [item for item in records if item["event"] == "step"]
    assert [item["step"] for item in steps] == list(range(1, 11))
    assert steps[-1]["tasks"] == 30
    assert any(item["event"] == "tracking_failure" for item in records)
    assert trainer.steps == 10
