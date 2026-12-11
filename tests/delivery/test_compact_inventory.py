"""Compact training transport preserves the public episode and resume contract."""

from pathlib import Path
from typing import Any

import pytest

from r0.modules import delivery as d
from r0.modules.episodes import Episode


def test_compact_inventory_trains_without_replay_archives(tmp_path: Path) -> None:
    manifest = d.build_manifest(small=True)
    options: dict[str, Any] = dict(
        source_revision="source", learner_identity="learner", storage_bytes=32 * 2**20
    )
    full = tmp_path / "full"
    compact = tmp_path / "compact"
    d.prepare_inventory(manifest, full, **options)
    reference = d.open_prepared_inventory(manifest, full, **options)
    try:
        expected: list[Episode] = []
        for _ in manifest.tasks:
            for episode in reference.next_batch():
                assert isinstance(episode, Episode)
                expected.append(episode)
            reference.acknowledge()
    finally:
        reference.close()
    receipt = d.export_compact_inventory(manifest, full, compact, **options)
    assert receipt["datasets"] == len(expected)
    assert receipt["bytes"] < receipt["replay_bytes"]
    # The GPU-side directory has no full generation archives.
    full.rename(tmp_path / "offline-provenance")
    source = d.open_compact_inventory(manifest, compact, batch_datasets=2, **options)
    try:
        state = source.state_dict()
        assert source.next_batch() == tuple(expected[:2])
        source.restore(state)
        for offset in range(0, len(expected), 2):
            assert source.next_batch() == tuple(expected[offset : offset + 2])
            source.acknowledge()
        assert source.state_dict()["cursor"] == len(expected)
        with pytest.raises(StopIteration):
            source.next_batch()
    finally:
        source.close()


def test_compact_corruption_and_wrong_identity_never_fall_back(tmp_path: Path) -> None:
    manifest = d.Manifest(d.build_manifest(small=True).tasks[:1])
    options: dict[str, Any] = dict(
        source_revision="source", learner_identity="learner", storage_bytes=32 * 2**20
    )
    full, compact = tmp_path / "full", tmp_path / "compact"
    d.prepare_inventory(manifest, full, **options)
    d.export_compact_inventory(manifest, full, compact, **options)
    wrong = options.copy()
    wrong["source_revision"] = "wrong"
    with pytest.raises(ValueError, match="identity"):
        d.open_compact_inventory(manifest, compact, **wrong)
    source = d.open_compact_inventory(manifest, compact, **options)
    try:
        path = next(compact.glob("*.npz"))
        path.write_bytes(b"corrupt")
        with pytest.raises(ValueError, match="content"):
            source.next_batch()
    finally:
        source.close()
    with pytest.raises(ValueError, match="content"):
        d.open_compact_inventory(manifest, compact, **options)
    path.unlink()
    with pytest.raises(ValueError, match="content"):
        d.open_compact_inventory(manifest, compact, **options)


def test_compact_output_budget_covers_staging(tmp_path: Path) -> None:
    manifest = d.Manifest(d.build_manifest(small=True).tasks[:1])
    options: dict[str, Any] = dict(
        source_revision="source", learner_identity="learner", storage_bytes=32 * 2**20
    )
    full, compact = tmp_path / "full", tmp_path / "compact"
    d.prepare_inventory(manifest, full, **options)
    constrained = options.copy()
    constrained["storage_bytes"] = 4096
    with pytest.raises(ValueError, match="storage allowance"):
        d.export_compact_inventory(manifest, full, compact, **constrained)
    assert not (compact / "inventory.json").exists()
    assert not list(compact.glob("*.pending"))
    assert sum(p.stat().st_size for p in compact.iterdir()) <= 4096
    receipt = d.export_compact_inventory(manifest, full, compact, **options)
    assert receipt["datasets"] == 1


def test_compact_training_has_identical_parameters_and_optimizer_state(tmp_path: Path) -> None:
    from r0.modules.model import LearnerConfig
    from r0.modules.training import Trainer, TrainingConfig

    manifest = d.build_manifest(small=True)
    options: dict[str, Any] = dict(
        source_revision="source", learner_identity="learner", storage_bytes=32 * 2**20
    )
    full, compact = tmp_path / "full", tmp_path / "compact"
    d.prepare_inventory(manifest, full, **options)
    d.export_compact_inventory(manifest, full, compact, **options)
    states: list[dict[str, Any]] = []
    for path, opener in ((full, d.open_prepared_inventory), (compact, d.open_compact_inventory)):
        source = opener(manifest, path, batch_datasets=2, **options)
        trainer = Trainer(
            TrainingConfig(max_steps=4, model=LearnerConfig(max_queries=8), tracking="disabled"),
            path / "training",
            source=source,
        )
        try:
            for _ in range(4):
                trainer.step()
            states.append(
                {"model": trainer.model.state_dict(), "optimizer": trainer.optimizer.state_dict()}
            )
        finally:
            trainer.finish()
            source.close()
    for key in ("model", "optimizer"):
        comparison = d.compare_training_states(states[0][key], states[1][key])
        assert comparison["matches"], comparison
        assert comparison["maximum_difference"] == 0


def test_compact_zero_budget_writes_no_files(tmp_path: Path) -> None:
    manifest = d.Manifest(d.build_manifest(small=True).tasks[:1])
    with pytest.raises(ValueError, match="storage allowance"):
        d.export_compact_inventory(
            manifest,
            tmp_path / "unused-replay",
            tmp_path / "compact",
            source_revision="source",
            learner_identity="learner",
            storage_bytes=0,
        )
    assert not list((tmp_path / "compact").iterdir())


def test_compact_consumption_keeps_inventory_immutable_at_exact_capacity(tmp_path: Path) -> None:
    manifest = d.Manifest(d.build_manifest(small=True).tasks[:1])
    options: dict[str, Any] = dict(
        source_revision="source", learner_identity="learner", storage_bytes=32 * 2**20
    )
    full, compact = tmp_path / "full", tmp_path / "compact"
    d.prepare_inventory(manifest, full, **options)
    d.export_compact_inventory(manifest, full, compact, **options)
    before = {p.name: p.read_bytes() for p in compact.iterdir()}
    options["storage_bytes"] = sum(len(data) for data in before.values())
    for _ in range(2):
        source = d.open_compact_inventory(manifest, compact, **options)
        try:
            source.next_batch()
            source.acknowledge()
        finally:
            source.close()
    assert {p.name: p.read_bytes() for p in compact.iterdir()} == before
