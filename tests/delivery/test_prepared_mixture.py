"""Public prepared mixture source preserves ordered delivery across reader changes."""

import hashlib
import json
from pathlib import Path

from r0.modules import delivery as d
from r0.modules.episodes import Episode, Feature, Row

RECIPE = "d" * 64


def inventory(folder: Path) -> str:
    folder.mkdir()
    tasks: list[dict[str, str | int]] = []
    for i in range(4):
        key = f"{i:064x}"
        path = folder / f"{key}.npz"
        episode = Episode(
            key,
            key,
            "regression",
            (Feature("x", "continuous"),),
            (Row("a", (1.0,)), Row("b", (2.0,))),
            (1.0, 2.0),
            (Row("c", (3.0,)),),
            (3.0,),
        )
        d.write_episode(path, episode, available_bytes=2**20)
        tasks.append(
            dict(
                identity=key,
                stratum="additive",
                size=path.stat().st_size,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            )
        )
    data = dict(recipe=RECIPE, tasks=tasks)
    key = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
    raw = json.dumps(dict(data, identity=key, first=48)).encode()
    (folder / "schedule.json").write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def test_restore_replays_pending_batch_with_a_different_reader_count(tmp_path: Path) -> None:
    folder = tmp_path / "ready"
    sha = inventory(folder)
    source = d.open_prepared_mixture(
        folder,
        schedule_sha256=sha,
        recipe_sha256=RECIPE,
        consumption_out=tmp_path / "first",
        storage_bytes=2**20,
        batch_datasets=2,
    )
    try:
        assert [e.episode_id for e in source.next_batch()] == [f"{i:064x}" for i in (0, 1)]
        source.acknowledge()
        source.next_batch()
        state = source.state_dict()
        assert state["cursor"] == 2
    finally:
        source.close()
    resumed = d.open_prepared_mixture(
        folder,
        schedule_sha256=sha,
        recipe_sha256=RECIPE,
        consumption_out=tmp_path / "second",
        storage_bytes=2**20,
        batch_datasets=2,
        workers=2,
    )
    try:
        resumed.restore(state)
        assert [e.episode_id for e in resumed.next_batch()] == [f"{i:064x}" for i in (2, 3)]
        resumed.acknowledge()
        assert resumed.state_dict()["cursor"] == 4
    finally:
        resumed.close()


def test_reject_changed_bytes_before_resume_and_during_read(tmp_path: Path) -> None:
    import pytest

    folder = tmp_path / "ready"
    sha = inventory(folder)
    path = folder / f"{0:064x}.npz"
    source = d.open_prepared_mixture(
        folder,
        schedule_sha256=sha,
        recipe_sha256=RECIPE,
        consumption_out=tmp_path / "read",
        storage_bytes=2**20,
    )
    try:
        path.write_bytes(b"X" * path.stat().st_size)
        with pytest.raises(ValueError, match="payload mismatch"):
            source.next_batch()
    finally:
        source.close()
    with pytest.raises(ValueError, match="payload mismatch"):
        d.open_prepared_mixture(
            folder,
            schedule_sha256=sha,
            recipe_sha256=RECIPE,
            consumption_out=tmp_path / "after",
            storage_bytes=2**20,
        )


def test_wrong_recipe_and_incomplete_schedule_fail_closed(tmp_path: Path) -> None:
    import pytest

    folder = tmp_path / "ready"
    sha = inventory(folder)
    with pytest.raises(ValueError, match="recipe"):
        d.open_prepared_mixture(
            folder,
            schedule_sha256=sha,
            recipe_sha256="a" * 64,
            consumption_out=tmp_path / "bad",
            storage_bytes=2**20,
        )
    (folder / "schedule.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="schedule"):
        d.open_prepared_mixture(
            folder,
            schedule_sha256=hashlib.sha256(b"{}").hexdigest(),
            recipe_sha256=RECIPE,
            consumption_out=tmp_path / "bad",
            storage_bytes=2**20,
        )


def test_real_trainer_resumes_at_acknowledged_prepared_update(tmp_path: Path) -> None:
    from r0.modules.training import Trainer, TrainingConfig

    folder = tmp_path / "ready"
    sha = inventory(folder)

    def reader(workers: int) -> d.DeliverySource:
        return d.open_prepared_mixture(
            folder,
            schedule_sha256=sha,
            recipe_sha256=RECIPE,
            consumption_out=tmp_path / f"reader-{workers}",
            storage_bytes=2**20,
            batch_datasets=2,
            workers=workers,
        )

    out = tmp_path / "trainer"
    initial = Trainer(TrainingConfig(max_steps=2, tracking="disabled"), out, source=reader(1))
    try:
        assert initial.step().task_ids == tuple(f"{i:064x}" for i in (0, 1))
        checkpoint = initial.checkpoint()
    finally:
        initial.finish()
        initial.source.close()
    resumed = Trainer.resume(checkpoint, out, source=reader(2))
    try:
        assert resumed.step().task_ids == tuple(f"{i:064x}" for i in (2, 3))
        assert resumed.steps == 2
        assert resumed.source.state_dict()["cursor"] == 4
    finally:
        resumed.finish()
        resumed.source.close()


def test_malformed_identity_fails_validation_before_lookup(tmp_path: Path) -> None:
    import pytest

    folder = tmp_path / "ready"
    inventory(folder)
    path = folder / "schedule.json"
    data = json.loads(path.read_bytes())
    data["tasks"][0]["identity"] = []
    items = dict(recipe=RECIPE, tasks=data["tasks"])
    data["identity"] = hashlib.sha256(json.dumps(items, sort_keys=True).encode()).hexdigest()
    raw = json.dumps(data).encode()
    path.write_bytes(raw)
    with pytest.raises(ValueError, match="invalid prepared task"):
        d.open_prepared_mixture(
            folder,
            schedule_sha256=hashlib.sha256(raw).hexdigest(),
            recipe_sha256=RECIPE,
            consumption_out=tmp_path / "bad",
            storage_bytes=2**20,
        )


def test_prefix_checks_full_schedule_and_bounds_payload_access(tmp_path: Path) -> None:
    import pytest

    folder = tmp_path / "ready"
    pin = inventory(folder)
    logs: list[str] = []

    def reader(limit: int | None) -> d.DeliverySource:
        return d.open_prepared_mixture(
            folder,
            schedule_sha256=pin,
            recipe_sha256=RECIPE,
            consumption_out=tmp_path / "events",
            storage_bytes=2**20,
            batch_datasets=2,
            workers=2,
            task_limit=limit,
            progress=logs.append,
        )

    # A probe must never open or speculate into unused payloads.
    tail = folder / f"{3:064x}.npz"
    tail.write_bytes(b"bad")
    source = reader(2)
    try:
        assert len(source.next_batch()) == 2
        source.acknowledge()
        assert source.submitted == 2
        with pytest.raises(StopIteration):
            source.next_batch()
    finally:
        source.close()
    assert "verified=2/2" in logs[-1]
    assert "files_per_second=" in logs[-1]
    assert "eta_seconds=" in logs[-1]
    with pytest.raises(ValueError, match="payload mismatch"):
        reader(None)
    for count in (0, 3, 6):
        with pytest.raises(ValueError, match="task limit|complete dataset batches"):
            reader(count)
    tail.unlink()
    with pytest.raises(ValueError, match="inventory file mismatch"):
        reader(2)
    tail.write_bytes(b"bad")
    (folder / f"{1:064x}.npz").write_bytes(b"bad")
    with pytest.raises(ValueError, match="payload mismatch"):
        reader(2)


def test_verification_reports_a_stalled_read(tmp_path: Path) -> None:
    from threading import Event
    from unittest.mock import patch

    folder = tmp_path / "ready"
    pin = inventory(folder)
    logs: list[str] = []
    release = Event()
    read = Path.read_bytes

    def slow_read(path: Path) -> bytes:
        if path.suffix == ".npz":
            assert release.wait(5)
        return read(path)

    def report(line: str) -> None:
        logs.append(line)
        if "verified=0/4 elapsed_seconds=10.1" in line:
            release.set()

    with (
        patch("r0.modules.delivery.lib.mixture.time") as clock,
        patch.object(Path, "read_bytes", slow_read),
    ):
        clock.monotonic.side_effect = [0.0, 0.0, 10.1, 10.1, 10.1, 10.1] + [10.2] * 30
        source = d.open_prepared_mixture(
            folder,
            schedule_sha256=pin,
            recipe_sha256=RECIPE,
            consumption_out=tmp_path / "events",
            storage_bytes=2**20,
            progress=report,
        )
        source.close()
    assert release.is_set()
    assert "verified=4/4" in logs[-1]
