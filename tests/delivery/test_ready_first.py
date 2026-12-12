"""Public rolling delivery under a controlled straggler and checkpoint rewind."""

import json
import threading
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any, cast

import pytest

from r0.modules import delivery as d


def test_free_worker_fills_batch_and_checkpoint_keeps_slow_draw(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = d.Manifest(d.build_manifest(small=True).tasks[:6])
    out = tmp_path / "queue"
    opts: dict[str, Any] = dict(
        source_revision="s",
        learner_identity="l",
        storage_bytes=200_000,
        dataset_bytes_upper=20_000,
        metadata_bytes=30_000,
        startup_datasets=2,
        batch_datasets=2,
        workers=2,
        producer_memory_bytes=2**30,
        producer_memory_budget_bytes=2**31,
        batching="ready-first",
    )
    source = d.RollingDeliverySource(manifest, out, **opts)
    release = threading.Event()
    delayed: list[threading.Thread] = []
    send = Connection.send

    def hold_third(connection: Connection, value: Any) -> None:
        if isinstance(value, tuple) and len(cast(tuple[Any, ...], value)) == 4 and value[0] == 2:

            def later() -> None:
                if release.wait(15):
                    send(connection, value)

            thread = threading.Thread(target=later)
            delayed.append(thread)
            thread.start()
        else:
            send(connection, value)

    monkeypatch.setattr(Connection, "send", hold_third)
    try:
        source.prepare()
        source.next_batch()
        source.acknowledge()
        earlier = source.state_dict()
        batch = source.next_batch()
        ledger = json.loads((out / "rolling.json").read_text())
        assert "2" in ledger["inflight"]
        assert [e.episode_id for e in batch] == [
            ledger["files"][str(i)]["episode_id"] for i in (3, 4)
        ]
        source.acknowledge()
        assert source.delivery_order == (0, 1, 3, 4)
        release.set()
        source.next_batch()
        source.restore(earlier)
        assert source.next_batch() == batch
        source.acknowledge()
        state = source.state_dict()
        path = tmp_path / "checkpoint"
        path.write_text(json.dumps(state))
        source.commit_checkpoint(state, path)
        assert (out / (manifest.tasks[2].identity + ".npz")).is_file()
        last = source.next_batch()
        assert [e.episode_id for e in last] == [
            json.loads((out / "rolling.json").read_text())["files"][str(i)]["episode_id"]
            for i in (2, 5)
        ]
    finally:
        release.set()
        for thread in delayed:
            thread.join()
        source.close()
    ordered: dict[str, Any] = {**opts, "batching": "ordered"}
    with pytest.raises(ValueError, match="identity"):
        d.RollingDeliverySource(manifest, out, **ordered)
    source = d.RollingDeliverySource(manifest, out, **opts)
    try:
        source.verify_prepared()
        with pytest.raises(ValueError, match="identity"):
            source.restore({**state, "order_sha256": "0" * 64})
        source.restore(state)
        assert source.next_batch() == last
        source.acknowledge()
        final = source.state_dict()
        path = tmp_path / "final"
        path.write_text(json.dumps(final))
        source.commit_checkpoint(final, path)
        assert not list(out.glob("*.npz"))
        assert json.loads((out / "rolling.json").read_text())["order"] == [0, 1, 3, 4, 2, 5]
        with pytest.raises(StopIteration):
            source.next_batch()
    finally:
        source.close()


def test_ready_first_rejects_tampered_order_and_retains_ordered_compatibility(
    tmp_path: Path,
) -> None:
    manifest = d.Manifest(d.build_manifest(small=True).tasks[:2])
    opts: dict[str, Any] = dict(
        source_revision="s",
        learner_identity="l",
        storage_bytes=80_000,
        dataset_bytes_upper=20_000,
        metadata_bytes=30_000,
        startup_datasets=2,
    )
    out = tmp_path / "queue"
    with pytest.raises(ValueError, match="batching"):
        d.RollingDeliverySource(manifest, out, **opts, batching="random")
    explicit: dict[str, Any] = {**opts, "batching": "ordered"}
    for settings in (opts, explicit):
        source = d.RollingDeliverySource(manifest, tmp_path / "ordered", **settings)
        try:
            assert source.state_dict() == {"identity": source.identity, "cursor": 0}
            assert "batching" not in source.binding
        finally:
            source.close()
    source = d.RollingDeliverySource(manifest, out, **opts, batching="ready-first")
    try:
        source.prepare()
        source.next_batch()
        assert not source.delivery_order
        source.acknowledge()
        assert source.delivery_order == (0,)
    finally:
        source.close()
    path = out / "rolling.json"
    ledger = json.loads(path.read_text())
    ledger["order"] = [1]
    path.write_text(json.dumps(ledger))
    with pytest.raises(ValueError, match="batch order"):
        d.RollingDeliverySource(manifest, out, **opts, batching="ready-first")
