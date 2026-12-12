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


class RecordingTracking:
    def __init__(self) -> None:
        self.metrics: list[dict[str, object]] = []

    def log(self, data: dict[str, object], *, step: int) -> None:
        self.metrics.append(data)

    def finish(self) -> None:
        pass


def test_variable_batches_log_actual_losses_without_missing_type_zeros(tmp_path: Path) -> None:
    import pytest

    from r0.modules.episodes import Episode
    from r0.modules.training import controlled_episode, query_loss

    class VariableSource:
        identity = "logging-example"

        def __init__(self) -> None:
            self.index = 0

        def next_batch(self) -> tuple[Episode, ...]:
            kinds = ("binary", "binary", "regression") if self.index == 0 else ("multiclass",)
            return tuple(controlled_episode(32, i, kind) for i, kind in enumerate(kinds))

        def acknowledge(self) -> None:
            self.index += 1

        def state_dict(self) -> dict[str, object]:
            return {"index": self.index}

        def restore(self, state: dict[str, object]) -> None:
            self.index = int(str(state["index"]))

        def close(self) -> None:
            pass

    source = VariableSource()
    sink = RecordingTracking()
    trainer = Trainer(
        TrainingConfig(max_steps=2, tracking="disabled"),
        tmp_path,
        source=source,
        tracking_sink=sink,
    )
    batch = source.next_batch()
    expected = [float(query_loss(trainer.model(e.predictor_view()), e).detach()) for e in batch]
    first = trainer.step()
    assert first.losses["binary"] == pytest.approx(sum(expected[:2]) / 2)
    assert first.overall_loss == pytest.approx(sum(expected) / 3)
    second = trainer.step()
    trainer.finish()
    assert sink.metrics[0]["loss/binary"] == pytest.approx(first.losses["binary"])
    assert sink.metrics[0]["loss/multiclass"] == pytest.approx(second.losses["multiclass"])
    assert sink.metrics[0]["overall_loss"] == pytest.approx(
        (first.overall_loss + second.overall_loss) / 2
    )


def test_attempt_history_links_checkpoint_and_resume(tmp_path: Path) -> None:
    import hashlib

    trainer = Trainer(TrainingConfig(max_steps=2, tracking="disabled"), tmp_path)
    trainer.step()
    checkpoint = trainer.checkpoint()
    trainer.finish("INTERRUPTED")
    before = trainer.trace_path.read_bytes()
    resumed = Trainer.resume(checkpoint, tmp_path)
    resumed.finish("FAILED")
    assert trainer.trace_path.read_bytes() == before
    assert resumed.run_id == trainer.run_id
    assert resumed.attempt_id != trainer.attempt_id
    original = [json.loads(line) for line in before.splitlines()]
    digest = hashlib.sha256((checkpoint / "manifest.json").read_bytes()).hexdigest()
    assert original[0]["source_identity"] == trainer.source.identity
    assert next(e for e in original if e["event"] == "checkpoint")["sha256"] == digest
    events = [json.loads(line) for line in resumed.trace_path.read_text().splitlines()]
    link = next(e for e in events if e["event"] == "resumed")
    assert link["previous_attempt"] == trainer.attempt_id
    assert link["sha256"] == digest
    assert events[-1]["status"] == "FAILED"
