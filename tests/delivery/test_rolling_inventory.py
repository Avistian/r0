"""Public rolling source lifecycle and durable recovery, using actual generation."""

import json
from pathlib import Path
from typing import Any

import pytest

from r0.modules import delivery as d


def options() -> dict[str, Any]:
    return dict(
        source_revision="source",
        learner_identity="learner",
        storage_bytes=40000,
        dataset_bytes_upper=20000,
        metadata_bytes=20000,
        startup_datasets=1,
    )


def manifest() -> d.Manifest:
    return d.Manifest(d.build_manifest(small=True).tasks[:3])


def checkpoint(source: d.RollingDeliverySource, path: Path) -> dict[str, object]:
    state = source.state_dict()
    path.write_text(json.dumps(state))
    source.commit_checkpoint(state, path)
    return state


def test_rolling_ack_is_not_checkpoint_and_resume_replays(tmp_path: Path) -> None:
    out = tmp_path / "queue"
    source = d.RollingDeliverySource(manifest(), out, **options())
    try:
        source.prepare()
        first = source.next_batch()
        source.acknowledge()
        assert len(list(out.glob("*.npz"))) >= 1
        assert source.checkpoint_required()
        with pytest.raises(ValueError, match="durable checkpoint required"):
            source.next_batch()
    finally:
        source.close()
    source = d.RollingDeliverySource(manifest(), out, **options())
    try:
        assert source.cursor == 0
        assert source.next_batch() == first
        source.acknowledge()
        state = checkpoint(source, tmp_path / "checkpoint.json")
        assert not (out / (manifest().tasks[0].identity + ".npz")).exists()
        with pytest.raises(ValueError, match="reclaimed"):
            source.restore(dict(identity=source.identity, cursor=0))
    finally:
        source.close()
    source = d.RollingDeliverySource(manifest(), out, **options())
    try:
        with pytest.raises(ValueError, match="restore"):
            source.next_batch()
        source.restore(state)
        for _ in range(2):
            source.next_batch()
            source.acknowledge()
            checkpoint(source, tmp_path / "checkpoint.json")
        assert source.cursor == 3
        with pytest.raises(StopIteration):
            source.next_batch()
        assert not list(out.glob("*.npz"))
        assert sum(p.stat().st_size for p in out.iterdir()) <= options()["storage_bytes"]
    finally:
        source.close()


def test_rolling_corruption_and_binding_never_regenerate(tmp_path: Path) -> None:
    out = tmp_path / "queue"
    source = d.RollingDeliverySource(manifest(), out, **options())
    source.prepare()
    source.close()
    wrong: dict[str, Any] = {**options(), "learner_identity": "different"}
    with pytest.raises(ValueError, match="identity"):
        d.RollingDeliverySource(manifest(), out, **wrong)
    next(out.glob("*.npz")).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="content"):
        d.RollingDeliverySource(manifest(), out, **options())


def test_rolling_failed_draw_stays_failed_and_budget_includes_staging(tmp_path: Path) -> None:
    constrained: dict[str, Any] = {**options(), "dataset_bytes_upper": 1, "storage_bytes": 20001}
    source = d.RollingDeliverySource(manifest(), tmp_path, **constrained)
    try:
        with pytest.raises(ValueError, match="storage allowance"):
            source.prepare()
    finally:
        source.close()
    ledger = json.loads((tmp_path / "rolling.json").read_text())
    assert ledger["failure"]["key"] == manifest().tasks[0].identity
    assert not list(tmp_path.glob("*.npz"))
    assert not list(tmp_path.glob("*.pending"))
    source = d.RollingDeliverySource(manifest(), tmp_path, **constrained)
    try:
        with pytest.raises(ValueError, match="retry disabled"):
            source.prepare()
    finally:
        source.close()


def test_rolling_checkpoint_verification_and_single_owner(tmp_path: Path) -> None:
    out = tmp_path / "queue"
    source = d.RollingDeliverySource(manifest(), out, **options())
    try:
        with pytest.raises(ValueError, match="owner"):
            d.RollingDeliverySource(manifest(), out, **options())
        source.next_batch()
        source.acknowledge()
        checkpoint(source, tmp_path / "checkpoint.json")
    finally:
        source.close()
    (tmp_path / "checkpoint.json").unlink()
    with pytest.raises(ValueError, match="checkpoint missing"):
        d.RollingDeliverySource(manifest(), out, **options())


def test_rolling_produces_during_pending_training(tmp_path: Path) -> None:
    import time

    roomy: dict[str, Any] = {**options(), "storage_bytes": 100000}
    source = d.RollingDeliverySource(manifest(), tmp_path, **roomy)
    try:
        source.prepare()
        assert source.metrics["produced"] == 1
        source.next_batch()
        deadline = time.monotonic() + 10
        while source.metrics["produced"] < 3 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert source.metrics["produced"] == 3
        assert source.cursor == 0
        assert source.pending is not None
    finally:
        source.close()


def test_rolling_journal_retains_per_family_evidence_after_reclaim(tmp_path: Path) -> None:
    out, evidence = tmp_path / "queue", tmp_path / "journal"
    source = d.RollingDeliverySource(manifest(), out, evidence_out=evidence, **options())
    try:
        source.next_batch()
        source.acknowledge()
        checkpoint(source, tmp_path / "checkpoint.json")
        assert not (out / (manifest().tasks[0].identity + ".npz")).exists()
    finally:
        source.close()
    records = [json.loads(line) for line in (evidence / "events.jsonl").read_text().splitlines()]
    produced = next(row for row in records if row["event"] == "produced")
    assert produced["key"] == manifest().tasks[0].identity
    assert produced["stratum"] == manifest().tasks[0].stratum
    assert produced["generation_seconds"] > 0
    assert produced["encode_seconds"] > 0
    assert produced["hash_seconds"] > 0
    assert produced["receipt"]["task_content"]
    assert produced["receipt"]["file"]["sha256"]
    assert produced["binding"]["source_revision"] == "source"
    started = next(row for row in records if row["event"] == "generation_started")
    assert started["request"] == manifest().document()["tasks"][0]["request"]
    assert any(row["event"] == "durable_checkpoint" for row in records)
    assert any(row["event"] == "reclaimed" for row in records)
    assert sum(p.stat().st_size for p in out.iterdir()) <= options()["storage_bytes"]
    with pytest.raises(ValueError, match="non-nested"):
        d.RollingDeliverySource(manifest(), out, evidence_out=out / "journal", **options())


def test_rolling_startup_verification_never_generates(tmp_path: Path) -> None:
    source = d.RollingDeliverySource(manifest(), tmp_path, **options())
    try:
        with pytest.raises(ValueError, match="prepare on CPU first"):
            source.verify_prepared()
        assert source.metrics["produced"] == 0
        assert not list(tmp_path.glob("*.npz"))
        source.prepare()
        source.verify_prepared()
        assert source.metrics["produced"] == 1
    finally:
        source.close()


def test_rolling_reopen_cannot_replace_checkpoint_without_restore(tmp_path: Path) -> None:
    out = tmp_path / "queue"
    source = d.RollingDeliverySource(manifest(), out, **options())
    try:
        source.next_batch()
        source.acknowledge()
        checkpoint(source, tmp_path / "durable.json")
    finally:
        source.close()
    source = d.RollingDeliverySource(manifest(), out, **options())
    try:
        before = (out / "rolling.json").read_bytes()
        fresh_checkpoint = tmp_path / "fresh.json"
        fresh_checkpoint.write_text(json.dumps(source.state_dict()))
        with pytest.raises(ValueError, match="restore.*before committing"):
            source.commit_checkpoint(source.state_dict(), fresh_checkpoint)
        assert (out / "rolling.json").read_bytes() == before
    finally:
        source.close()
