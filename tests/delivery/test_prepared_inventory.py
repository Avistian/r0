"""CPU preparation and GPU consumption must be separate, identity-bound phases."""

from pathlib import Path

import pytest

from r0.modules import delivery as d


def test_prepared_inventory_is_bound_and_resumes_without_generation(tmp_path: Path) -> None:
    manifest = d.Manifest(d.build_manifest(small=True).tasks[:2])
    receipt = d.prepare_inventory(
        manifest,
        tmp_path,
        source_revision="source-a",
        learner_identity="model-a",
        storage_bytes=32 * 2**20,
    )
    assert receipt["datasets"] == 2
    with pytest.raises(ValueError, match="identity"):
        d.open_prepared_inventory(
            manifest,
            tmp_path,
            source_revision="source-b",
            learner_identity="model-a",
            storage_bytes=32 * 2**20,
        )
    source = d.open_prepared_inventory(
        manifest,
        tmp_path,
        source_revision="source-a",
        learner_identity="model-a",
        storage_bytes=32 * 2**20,
    )
    try:
        first = source.next_batch()
        source.acknowledge()
        state = source.state_dict()
        source.restore(state)
        assert source.next_batch()[0].episode_id != first[0].episode_id
        source.acknowledge()
        with pytest.raises(StopIteration):
            source.next_batch()
    finally:
        source.close()
    archive = next((tmp_path / "tasks").glob("*.zip"))
    archive.unlink()
    with pytest.raises(ValueError, match="inventory"):
        d.open_prepared_inventory(
            manifest,
            tmp_path,
            source_revision="source-a",
            learner_identity="model-a",
            storage_bytes=32 * 2**20,
        )


def test_prepared_batches_acknowledge_only_after_the_optimizer_update(tmp_path: Path) -> None:
    manifest = d.Manifest(d.build_manifest(small=True).tasks[:2])
    d.prepare_inventory(
        manifest,
        tmp_path,
        source_revision="source-a",
        learner_identity="model-a",
        storage_bytes=32 * 2**20,
    )
    source = d.open_prepared_inventory(
        manifest,
        tmp_path,
        source_revision="source-a",
        learner_identity="model-a",
        storage_bytes=32 * 2**20,
        batch_datasets=2,
    )
    try:
        state = source.state_dict()
        episodes = source.next_batch()
        assert len(episodes) == 2
        assert source.state_dict() == state
        source.restore(state)
        assert [e.episode_id for e in source.next_batch()] == [e.episode_id for e in episodes]
        source.acknowledge()
        assert source.state_dict()["cursor"] == 2
    finally:
        source.close()


def test_preparation_does_not_relabel_unbound_archives(tmp_path: Path) -> None:
    manifest = d.Manifest(d.build_manifest(small=True).tasks[:1])
    old = d.DeliverySource(manifest, tmp_path, mode="saved")
    try:
        old.prepare()
    finally:
        old.close()
    with pytest.raises(ValueError, match="unbound"):
        d.prepare_inventory(
            manifest,
            tmp_path,
            source_revision="new-source",
            learner_identity="model",
            storage_bytes=32 * 2**20,
        )


def test_prepared_measurement_accounts_for_completed_training_updates(tmp_path: Path) -> None:
    from r0.modules.model import LearnerConfig
    from r0.modules.training import TrainingConfig, run_training

    manifest = d.build_manifest(small=True)
    inventory = tmp_path / "inventory"
    receipt = d.prepare_inventory(
        manifest,
        inventory,
        source_revision="source",
        learner_identity="model",
        storage_bytes=32 * 2**20,
    )
    assert receipt["generated_this_attempt"] == 8
    assert sum(row["stored_bytes"] for row in receipt["per_family"].values()) == receipt["bytes"]
    source = d.open_prepared_inventory(
        manifest,
        inventory,
        source_revision="source",
        learner_identity="model",
        storage_bytes=32 * 2**20,
        batch_datasets=2,
    )
    try:
        report = run_training(
            TrainingConfig(max_steps=4, model=LearnerConfig(max_queries=8), tracking="disabled"),
            tmp_path / "training",
            source=source,
        )
        assert report["status"] == "PASS"
        measurement = d.summarize_prepared_supply(source, warmup_updates=1)
        assert measurement["measured_updates"] == 3
        assert measurement["datasets"] == 6
        assert measurement["datasets_per_second"] > 0
        assert 0 <= measurement["data_wait_fraction"] <= 1
    finally:
        source.close()
