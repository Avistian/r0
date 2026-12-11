from pathlib import Path

from r0.modules.delivery import DeliverySource, Manifest, TaskSpec
from r0.modules.episodes import CompactEpisode, Episode
from r0.modules.generation import RunRequest
from r0.modules.priors import LinearRecipe


def manifest() -> Manifest:
    return Manifest(
        tuple(
            TaskSpec(
                "linear",
                RunRequest(
                    LinearRecipe(
                        rows=16, context_rows=8, features=1, signal_features=1, active_features=1
                    ),
                    seed=33,
                    start=i,
                    count=1,
                    max_seconds=10,
                    max_bytes=1000000,
                ),
            )
            for i in range(3)
        )
    )


def test_restart_changes_workers_without_consuming_prefetch(tmp_path: Path) -> None:
    plan = manifest()
    source = DeliverySource(plan, tmp_path / "first", workers=1, prefetch=2, passes=2)
    first = source.next_batch()
    source.acknowledge()
    state = source.state_dict()
    pending = source.next_batch()
    source.close()
    resumed = DeliverySource(plan, tmp_path / "resumed", workers=2, prefetch=4, passes=2)
    resumed.restore(state)
    assert resumed.next_batch() == pending
    resumed.acknowledge()
    observed = [first[0].episode_id, pending[0].episode_id]
    for _ in range(4):
        observed.append(resumed.next_batch()[0].episode_id)
        resumed.acknowledge()
    resumed.close()
    assert observed[:3] == observed[3:]
    assert len(set(observed)) == 3


def test_saved_and_cached_modes_deliver_identical_tasks(tmp_path: Path) -> None:
    import json

    plan = manifest()
    sequences: list[list[tuple[Episode | CompactEpisode, ...]]] = []
    for mode in ("stream", "saved", "cache"):
        for compression in ("stored", "deflate"):
            out = tmp_path / f"{mode}-{compression}"
            source = DeliverySource(
                plan,
                out,
                mode=mode,
                compression=compression,
                cache_bytes=1000000,
                storage_bytes=2000000,
                passes=2,
                prefetch=4,
            )
            source.prepare()
            sequence: list[tuple[Episode | CompactEpisode, ...]] = []
            for _ in range(6):
                sequence.append(source.next_batch())
                source.acknowledge()
            source.close()
            sequences.append(sequence)
            events = [json.loads(line) for line in (out / "events.jsonl").read_text().splitlines()]
            generated = [e for e in events if e["event"] == "accepted"]
            assert len(generated) == (6 if mode == "stream" else 3)
    assert all(sequence == sequences[0] for sequence in sequences)


def test_oversized_cache_bypasses_and_corruption_is_not_regenerated(tmp_path: Path) -> None:
    import pytest

    plan = manifest()
    source = DeliverySource(
        plan, tmp_path / "tiny", mode="cache", cache_bytes=4096, storage_bytes=1000000, passes=2
    )
    observed: list[tuple[Episode | CompactEpisode, ...]] = []
    for _ in range(6):
        observed.append(source.next_batch())
        source.acknowledge()
    source.close()
    assert observed[:3] == observed[3:]
    saved = DeliverySource(
        plan, tmp_path / "saved", mode="saved", cache_bytes=1000000, storage_bytes=2000000
    )
    saved.prepare()
    saved.close()
    archive = next((tmp_path / "saved" / "tasks").glob("*.zip"))
    archive.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        DeliverySource(
            plan, tmp_path / "saved", mode="saved", cache_bytes=1000000, storage_bytes=2000000
        )


def test_valid_archive_for_wrong_requested_task_is_refused(tmp_path: Path) -> None:
    import shutil

    import pytest

    plan = manifest()
    source = DeliverySource(
        plan, tmp_path, mode="saved", cache_bytes=1000000, storage_bytes=2000000
    )
    source.prepare()
    paths = [tmp_path / "tasks" / f"{spec.identity}.zip" for spec in plan.tasks]
    shutil.copyfile(paths[1], paths[0])
    shutil.copyfile(paths[1].with_suffix(".json"), paths[0].with_suffix(".json"))
    try:
        with pytest.raises(ValueError, match="request"):
            source.next_batch()
    finally:
        source.close()


def test_cache_pressure_regenerates_without_changing_content(tmp_path: Path) -> None:
    import json

    plan = manifest()
    source = DeliverySource(
        plan, tmp_path, mode="cache", cache_bytes=9000, storage_bytes=2000000, passes=2, prefetch=1
    )
    observed: list[tuple[Episode | CompactEpisode, ...]] = []
    for _ in range(6):
        observed.append(source.next_batch())
        source.acknowledge()
    source.close()
    assert observed[:3] == observed[3:]
    events = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]
    assert len([e for e in events if e["event"] == "accepted"]) > 3
    assert any(e["event"] in ("evicted", "cache_refused") for e in events)


def test_restart_preserves_lru_order(tmp_path: Path) -> None:
    import json

    plan = Manifest(tuple(sorted(manifest().tasks, key=lambda x: x.identity, reverse=True)))
    first = DeliverySource(plan, tmp_path, mode="cache", cache_bytes=9000, storage_bytes=2000000)
    for _ in range(2):
        first.next_batch()
        first.acknowledge()
    state = first.state_dict()
    first.close()
    resumed = DeliverySource(plan, tmp_path, mode="cache", cache_bytes=9000, storage_bytes=2000000)
    resumed.restore(state)
    resumed.next_batch()
    resumed.acknowledge()
    resumed.close()
    events = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]
    evicted = [e["key"] for e in events if e["event"] == "evicted"]
    assert evicted == [plan.tasks[0].identity]
