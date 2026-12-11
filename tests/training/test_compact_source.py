"""Compact delivery shares optimizer, failure evidence and durable cursor semantics."""

import json
from pathlib import Path
from typing import Any

import pytest
import torch

from r0.modules import delivery as d
from r0.modules.episodes import CompactEpisode
from r0.modules.model import LearnerConfig
from r0.modules.training import Trainer, TrainingConfig


def inventory(tmp_path: Path) -> tuple[d.Manifest, Path, dict[str, Any]]:
    manifest = d.build_manifest(small=True)
    options: dict[str, Any] = dict(
        source_revision="source", learner_identity="learner", storage_bytes=32 * 2**20
    )
    replay, compact = tmp_path / "replay", tmp_path / "compact"
    d.prepare_inventory(manifest, replay, **options)
    d.export_compact_inventory(manifest, replay, compact, **options)
    return manifest, compact, options


def test_tensor_compact_source_matches_scalar_optimizer_updates(tmp_path: Path) -> None:
    manifest, compact, options = inventory(tmp_path)
    states: list[dict[str, Any]] = []
    for tensor_path in (False, True):
        source = d.open_compact_inventory(
            manifest,
            compact,
            batch_datasets=2,
            tensor_path=tensor_path,
            consumption_out=tmp_path / f"supply-{tensor_path}",
            **options,
        )
        trainer = Trainer(
            TrainingConfig(max_steps=4, model=LearnerConfig(max_queries=8), tracking="disabled"),
            tmp_path / f"train-{tensor_path}",
            source=source,
        )
        try:
            for _ in range(4):
                trainer.step()
            states.append(
                {
                    "model": trainer.model.state_dict(),
                    "optimizer": trainer.optimizer.state_dict(),
                    "source": source.state_dict(),
                    "examples": trainer.examples,
                }
            )
        finally:
            trainer.finish()
    assert states[0]["source"] == states[1]["source"]
    assert states[0]["examples"] == states[1]["examples"]
    for key in ("model", "optimizer"):
        result = d.compare_training_states(states[0][key], states[1][key])
        assert result["matches"], result
        assert result["maximum_difference"] == 0


def test_compact_failure_is_json_safe_and_does_not_acknowledge(tmp_path: Path) -> None:
    manifest, compact, options = inventory(tmp_path)
    source = d.open_compact_inventory(manifest, compact, tensor_path=True, **options)
    trainer = Trainer(
        TrainingConfig(max_steps=2, model=LearnerConfig(max_queries=8), tracking="disabled"),
        tmp_path / "training",
        source=source,
    )
    try:
        initial = source.state_dict()
        with torch.no_grad():
            next(trainer.model.parameters()).fill_(float("nan"))
        with pytest.raises(ValueError, match="nonfinite"):
            trainer.step()
        failure = json.loads((trainer.trace_path.parent / "failed-update.json").read_text())
        assert failure["episodes"]
        assert failure["source"] == initial == source.state_dict()
        assert trainer.steps == 0
        source.restore(initial)
        (episode,) = source.next_batch()
        assert isinstance(episode, CompactEpisode)
        assert failure["episodes"] == json.loads(json.dumps([episode.diagnostic_document()]))
        assert not hasattr(episode.predictor_view(), "query_targets")
        assert source.state_dict() == initial
    finally:
        trainer.finish("FAILED")


def test_rolling_tensor_path_preserves_pending_and_restore(tmp_path: Path) -> None:
    manifest = d.Manifest(d.build_manifest(small=True).tasks[:2])
    source = d.RollingDeliverySource(
        manifest,
        tmp_path / "rolling",
        source_revision="source",
        learner_identity="learner",
        storage_bytes=16 * 2**20,
        dataset_bytes_upper=2**20,
        startup_datasets=2,
        batch_datasets=2,
        tensor_path=True,
    )
    try:
        source.prepare()
        initial = source.state_dict()
        episodes = source.next_batch()
        assert all(isinstance(episode, CompactEpisode) for episode in episodes)
        with pytest.raises(ValueError, match="awaiting acknowledgement"):
            source.next_batch()
        assert source.state_dict() == initial
        source.restore(initial)
        restored = source.next_batch()
        assert [e.episode_id for e in restored] == [e.episode_id for e in episodes]
        source.acknowledge()
        assert source.state_dict()["cursor"] == 2
        assert source.measurements[-1]["targets"] == sum(len(e.query_ids) for e in episodes)
    finally:
        source.close()


@pytest.mark.parametrize("rolling", [False, True])
def test_compact_checkpoint_resume_matches_uninterrupted_updates(
    tmp_path: Path,
    rolling: bool,
) -> None:
    manifest, compact, options = inventory(tmp_path)
    config = TrainingConfig(
        max_steps=4,
        checkpoint_steps=1000,
        model=LearnerConfig(max_queries=8),
        tracking="disabled",
    )

    def reopen() -> d.DeliverySource | d.RollingDeliverySource:
        if rolling:
            return d.RollingDeliverySource(
                manifest,
                tmp_path / "rolling",
                source_revision="source",
                learner_identity="learner",
                storage_bytes=65536 + 2 * 12288,
                metadata_bytes=65536,
                dataset_bytes_upper=12288,
                startup_datasets=2,
                batch_datasets=2,
                tensor_path=True,
            )
        return d.open_compact_inventory(
            manifest,
            compact,
            batch_datasets=2,
            tensor_path=True,
            consumption_out=tmp_path / "resumed-supply",
            **options,
        )

    source = reopen()
    trainer = Trainer(config, tmp_path / "resumed", source=source)
    try:
        first = trainer.step()
        checkpoint = trainer.checkpoint()
        checkpoint_state = source.state_dict()
        assert checkpoint_state["cursor"] == 2
    finally:
        trainer.finish()
    source = reopen()
    trainer = Trainer.resume(checkpoint, tmp_path / "resumed", source=source)
    try:
        assert source.state_dict() == checkpoint_state
        resumed_ids = [first.task_ids]
        for _ in range(3):
            resumed_ids.append(trainer.step().task_ids)
        trainer.checkpoint()
        actual = {"model": trainer.model.state_dict(), "optimizer": trainer.optimizer.state_dict()}
        assert source.state_dict()["cursor"] == len(manifest.tasks)
    finally:
        trainer.finish()
    baseline_source = d.open_compact_inventory(
        manifest,
        compact,
        batch_datasets=2,
        tensor_path=True,
        consumption_out=tmp_path / "baseline-supply",
        **options,
    )
    baseline = Trainer(config, tmp_path / "baseline", source=baseline_source)
    try:
        expected_ids = [baseline.step().task_ids for _ in range(4)]
        assert resumed_ids == expected_ids
        for key, expected in (
            ("model", baseline.model.state_dict()),
            ("optimizer", baseline.optimizer.state_dict()),
        ):
            comparison = d.compare_training_states(expected, actual[key])
            assert comparison["matches"], comparison
            assert comparison["maximum_difference"] == 0
    finally:
        baseline.finish()
    if rolling:
        ledger = json.loads((tmp_path / "rolling/rolling.json").read_text())
        assert ledger["durable_cursor"] == len(manifest.tasks)
        assert not list((tmp_path / "rolling").glob("*.npz"))
