"""Public spawned rolling producers preserve ordered finite input and reservations."""

import json
from pathlib import Path
from typing import Any, cast

import pytest

from r0.modules import delivery as d


def options(workers: int) -> dict[str, Any]:
    return dict(
        source_revision="source",
        learner_identity="learner",
        storage_bytes=200_000,
        dataset_bytes_upper=20_000,
        metadata_bytes=30_000,
        startup_datasets=3,
        workers=workers,
        producer_memory_bytes=2**30,
        producer_memory_budget_bytes=workers * 2**30,
    )


def manifest() -> d.Manifest:
    return d.Manifest(d.build_manifest(small=True).tasks[:3])


def test_parallel_admission_precedes_filesystem_creation(tmp_path: Path) -> None:
    opts = options(2)
    opts["producer_memory_budget_bytes"] = 2**30
    with pytest.raises(ValueError, match="memory"):
        d.RollingDeliverySource(manifest(), tmp_path / "queue", **opts)
    assert not (tmp_path / "queue").exists()


@pytest.mark.parametrize("workers", [1, 2, 4])
def test_spawned_producers_match_serial_order_and_reopen(tmp_path: Path, workers: int) -> None:
    opts = options(workers)
    serial_opts = {
        k: v for k, v in opts.items() if not k.startswith("producer_") and k != "workers"
    }
    serial = d.RollingDeliverySource(manifest(), tmp_path / "serial", **serial_opts)
    parallel = d.RollingDeliverySource(manifest(), tmp_path / "parallel", **opts)
    try:
        serial.prepare()
        parallel.prepare()
        for _ in range(3):
            assert parallel.next_batch() == serial.next_batch()
            serial.acknowledge()
            parallel.acknowledge()
        assert serial.identity != parallel.identity
    finally:
        serial.close()
        parallel.close()
    ledger = json.loads((tmp_path / "parallel/rolling.json").read_text())
    assert ledger["inflight"] == {}
    assert ledger["failure"] is None
    reopened = d.RollingDeliverySource(manifest(), tmp_path / "parallel", **opts)
    try:
        reopened.verify_prepared()
        assert reopened.cursor == 0
    finally:
        reopened.close()
    assert sum(p.stat().st_size for p in (tmp_path / "parallel").iterdir()) <= opts["storage_bytes"]


def test_spawned_encoding_failure_is_terminal_and_not_retried(tmp_path: Path) -> None:
    opts: dict[str, Any] = {**options(2), "dataset_bytes_upper": 1}
    source = d.RollingDeliverySource(manifest(), tmp_path / "queue", **opts)
    try:
        with pytest.raises(ValueError, match="storage allowance"):
            source.prepare()
    finally:
        source.close()
    ledger = json.loads((tmp_path / "queue/rolling.json").read_text())
    assert ledger["failure"] is not None
    assert ledger["inflight"]
    source = d.RollingDeliverySource(manifest(), tmp_path / "queue", **opts)
    try:
        with pytest.raises(ValueError, match="retry disabled"):
            source.prepare()
    finally:
        source.close()


def test_out_of_order_completion_keeps_task_order_and_disk_reservations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os
    import signal
    import threading
    import time
    from multiprocessing.connection import Connection

    opts: dict[str, Any] = {**options(2), "startup_datasets": 2, "storage_bytes": 70_000}
    source = d.RollingDeliverySource(manifest(), tmp_path / "queue", **opts)
    send = Connection.send
    observed: list[int] = []
    resume_threads: list[threading.Thread] = []

    def delayed(connection: Connection, value: Any) -> None:
        if isinstance(value, tuple) and len(cast(tuple[Any, ...], value)) == 4 and value[0] == 0:
            events = [
                json.loads(line)
                for line in (source.evidence_out / "events.jsonl").read_text().splitlines()
            ]
            leader = [e["pid"] for e in events if e["event"] == "generation_started"][-1]
            children = Path(f"/proc/{leader}/task/{leader}/children").read_text().split()
            assert len(children) == 1
            child = int(children[0])
            os.kill(child, signal.SIGSTOP)

            def resume() -> None:
                try:
                    deadline = time.monotonic() + 10
                    while time.monotonic() < deadline:
                        ledger = json.loads((source.out / "rolling.json").read_text())
                        if "1" in ledger["files"]:
                            observed.append(1)
                            assert "0" in ledger["inflight"]
                            assert ledger["durable_cursor"] == 0
                            break
                        time.sleep(0.01)
                finally:
                    os.kill(child, signal.SIGCONT)

            thread = threading.Thread(target=resume)
            thread.start()
            resume_threads.append(thread)
        send(connection, value)

    monkeypatch.setattr(Connection, "send", delayed)
    try:
        source.prepare()
        assert observed == [1]
        episodes = source.next_batch()
        ledger = json.loads((source.out / "rolling.json").read_text())
        assert episodes[0].source_task_id == ledger["files"]["0"]["source_task_id"]
        assert sum(p.stat().st_size for p in source.out.iterdir()) <= opts["storage_bytes"]
    finally:
        for thread in resume_threads:
            thread.join(timeout=15)
        source.close()


@pytest.mark.parametrize("interrupted", [False, True])
def test_owner_death_terminates_persistent_worker_groups(tmp_path: Path, interrupted: bool) -> None:
    import os
    import subprocess
    import sys
    import time

    script = tmp_path / "owner.py"
    script.write_text("""import time
import sys
from multiprocessing.connection import Connection
from pathlib import Path
from r0.modules import delivery as d
if __name__ == '__main__':
    out = Path(__file__).parent
    manifest = d.Manifest(d.build_manifest(small=True).tasks[:2])
    source = d.RollingDeliverySource(manifest, out/'queue',
        source_revision='source', learner_identity='learner', storage_bytes=100000,
        dataset_bytes_upper=20000, metadata_bytes=20000, startup_datasets=2,
        workers=2, producer_memory_bytes=2**30, producer_memory_budget_bytes=2**31)
    if sys.argv[1] == 'interrupt':
        send = Connection.send
        def interrupted_send(connection, value):
            send(connection, value)
            if isinstance(value, tuple) and len(value) == 4 and value[0] == 0:
                (out/'ready').write_text('ready')
                time.sleep(60)
        Connection.send = interrupted_send
    source.prepare()
    (out/'ready').write_text('ready')
    time.sleep(60)
""")
    owner = subprocess.Popen(
        [sys.executable, str(script), "interrupt" if interrupted else "idle"], env=dict(os.environ)
    )
    try:
        deadline = time.monotonic() + 45
        while not (tmp_path / "ready").exists():
            assert owner.poll() is None
            assert time.monotonic() < deadline
            time.sleep(0.05)
        events = [
            json.loads(line)
            for line in (tmp_path / "queue-evidence/events.jsonl").read_text().splitlines()
        ]
        leaders = [event["pid"] for event in events if event["event"] == "worker_started"]
        children = [
            int(child)
            for pid in leaders
            for child in Path(f"/proc/{pid}/task/{pid}/children").read_text().split()
        ]
        assert len(leaders) == len(children) == 2
        owner.kill()
        owner.wait(timeout=5)
        deadline = time.monotonic() + 10
        for pid in leaders + children:
            while True:
                try:
                    status = Path(f"/proc/{pid}/status").read_text()
                except (FileNotFoundError, ProcessLookupError):
                    break
                if "State:\tZ" in status:
                    break
                assert time.monotonic() < deadline, f"orphaned producer {pid}"
                time.sleep(0.02)
    finally:
        if owner.poll() is None:
            owner.kill()
        owner.wait(timeout=5)
    if interrupted:
        opts: dict[str, Any] = {
            **options(2),
            "startup_datasets": 2,
            "storage_bytes": 100000,
            "metadata_bytes": 20000,
        }
        bound = d.Manifest(d.build_manifest(small=True).tasks[:2])
        source = d.RollingDeliverySource(bound, tmp_path / "queue", **opts)
        try:
            with pytest.raises(ValueError, match="retry disabled"):
                source.prepare()
        finally:
            source.close()


@pytest.mark.parametrize("batching", ["ordered", "ready-first"])
def test_parallel_checkpoint_recovery_does_not_regenerate_published_tasks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, batching: str
) -> None:
    import threading
    from multiprocessing.connection import Connection

    opts = options(2)
    opts["batching"] = batching
    if batching == "ready-first":
        opts.update(workers=1, startup_datasets=1)
    out = tmp_path / "queue"
    source = d.RollingDeliverySource(manifest(), out, **opts)
    reserved = threading.Event()
    poll = Connection.poll

    def defer_result(connection: Connection, timeout: float = 0.0) -> bool:
        # Keep the second draw outstanding until graceful close begins.
        if not source.closed:
            reserved.set()
            return False
        return poll(connection, timeout)

    with monkeypatch.context() as patch:
        try:
            source.prepare()
            if batching == "ready-first":
                patch.setattr(Connection, "poll", defer_result)
            first = source.next_batch()
            source.acknowledge()
            state = source.state_dict()
            checkpoint = tmp_path / "learner.json"
            checkpoint.write_text(json.dumps(state))
            source.commit_checkpoint(state, checkpoint)
            if batching == "ready-first":
                assert reserved.wait(5)
        finally:
            source.close()
    if batching == "ready-first":
        assert source.metrics["produced"] == 2
    source = d.RollingDeliverySource(manifest(), out, **opts)
    try:
        with pytest.raises(ValueError, match="restore"):
            source.next_batch()
        source.restore(state)
        second = source.next_batch()
        assert second[0].source_task_id != first[0].source_task_id
        source.acknowledge()
        third = source.next_batch()
        source.acknowledge()
        assert len({batch[0].source_task_id for batch in (first, second, third)}) == 3
    finally:
        source.close()
    events = [
        json.loads(line) for line in (source.evidence_out / "events.jsonl").read_text().splitlines()
    ]
    assert [event["index"] for event in events if event["event"] == "generation_started"] == [
        0,
        1,
        2,
    ]
    ledger = json.loads((out / "rolling.json").read_text())
    assert ledger["durable_cursor"] == 1
    assert "0" not in ledger["files"]


def test_public_memory_requirement_includes_concurrent_encoding_staging() -> None:
    assert d.rolling_producer_memory_requirement(manifest(), 20_000) == 256 * 1024**2 + 40_000
    with pytest.raises(ValueError, match="positive integer"):
        d.rolling_producer_memory_requirement(manifest(), 0)


def test_dead_supervisor_cleanup_still_terminates_execution_group(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import contextlib
    import os
    import signal
    import time
    from multiprocessing.connection import Connection

    source = d.RollingDeliverySource(manifest(), tmp_path / "queue", **options(1))
    send = Connection.send
    children: list[int] = []

    def killed(connection: Connection, value: Any) -> None:
        if isinstance(value, tuple) and len(cast(tuple[Any, ...], value)) == 4 and value[0] == 0:
            events = [
                json.loads(line)
                for line in (source.evidence_out / "events.jsonl").read_text().splitlines()
            ]
            leader = [e["pid"] for e in events if e["event"] == "generation_started"][-1]
            child = int(Path(f"/proc/{leader}/task/{leader}/children").read_text().split()[0])
            children.append(child)
            os.kill(child, signal.SIGSTOP)
            send(connection, value)
            os.kill(leader, signal.SIGKILL)
            return
        send(connection, value)

    monkeypatch.setattr(Connection, "send", killed)
    try:
        with pytest.raises(ValueError, match="exited without a result"):
            source.prepare()
        source.close()
        assert len(children) == 1
        deadline = time.monotonic() + 2
        while True:
            try:
                status = Path(f"/proc/{children[0]}/status").read_text()
            except (FileNotFoundError, ProcessLookupError):
                break
            if "State:\tZ" in status:
                break
            assert time.monotonic() < deadline, "execution child survived dead supervisor cleanup"
            time.sleep(0.01)
    finally:
        for pid in children:
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)
        source.close()


def test_unpublished_inventory_file_is_not_ignored_by_parallel_disk_admission(
    tmp_path: Path,
) -> None:
    source = d.RollingDeliverySource(manifest(), tmp_path / "queue", **options(2))
    source.close()
    (tmp_path / "queue/orphan.npz").write_bytes(b"x" * 180_000)
    with pytest.raises(ValueError, match="unrecognized|unpublished"):
        d.RollingDeliverySource(manifest(), tmp_path / "queue", **options(2))
