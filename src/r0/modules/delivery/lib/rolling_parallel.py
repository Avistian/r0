"""Owner-side reservations, publication and terminal failure for spawned producers."""

# Internal delivery coordinator shares its owner state, never a public facade seam.
# pyright: reportPrivateUsage=false

import threading
import time
from dataclasses import asdict
from typing import TYPE_CHECKING, Any

from r0.modules.delivery.lib.compact import _file  # pyright: ignore[reportPrivateUsage]
from r0.modules.delivery.lib.contracts import Manifest
from r0.modules.delivery.lib.rolling_workers import Producer
from r0.modules.priors import CausalLimits

if TYPE_CHECKING:
    from r0.modules.delivery.lib.rolling import RollingDeliverySource


def rolling_producer_memory_requirement(manifest: Manifest, dataset_bytes_upper: int) -> int:
    """Declared construction plus encoding reservation, not measured process RSS.

    Callers reserve interpreter, supervisor and learner headroom separately.
    """
    if type(dataset_bytes_upper) is not int or dataset_bytes_upper <= 0:
        raise ValueError("dataset reservation must be a positive integer")
    required = max(
        (task.request.causal_limits or CausalLimits()).working_bytes for task in manifest.tasks
    )
    return required + 2 * dataset_bytes_upper


def parallel_binding(
    manifest: Manifest,
    workers: int,
    memory: int | None,
    budget: int | None,
    dataset_bytes_upper: int,
) -> dict[str, Any]:
    if type(workers) is not int or not 1 <= workers <= 64:
        raise ValueError("rolling workers must be an integer in 1..64")
    if workers == 1 and memory is None and budget is None:
        return {}
    if type(memory) is not int or type(budget) is not int or memory <= 0 or budget <= 0:
        raise ValueError("process producers require explicit positive memory reservations")
    required = rolling_producer_memory_requirement(manifest, dataset_bytes_upper)
    if memory < required or workers * memory > budget:
        raise ValueError(
            "producer memory reservation does not cover construction/encoding or workers"
        )
    return dict(
        version="rolling-inventory-processes-v2",
        workers=workers,
        producer_memory_bytes=memory,
        producer_memory_budget_bytes=budget,
        producer_backend="persistent-spawn-supervised-v1",
    )


class ParallelProduction:
    def __init__(self, source: "RollingDeliverySource", workers: int):
        self.source, self.count = source, workers
        self.workers: list[Producer] = []
        self.lock = threading.Lock()

    def space(self) -> bool:
        source = self.source
        reserved_paths = {
            path
            for key in source._ledger.get("inflight", {})
            for path in (source._path(int(key)), source._path(int(key)).with_suffix(".pending"))
        }
        data = sum(
            path.stat().st_size
            for path in source.out.iterdir()
            if path.name not in ("owner.lock", "rolling.json", "rolling.pending")
            and path not in reserved_paths
        )
        reserved = len(source._ledger.get("inflight", {})) * source.dataset_bytes_upper
        return (
            data + reserved + source.dataset_bytes_upper + source.metadata_bytes
            <= source.storage_bytes
        )

    def verify_files(self) -> None:
        source = self.source
        allowed = {"owner.lock", "rolling.json", "rolling.pending"}
        allowed.update(source._path(int(key)).name for key in source._ledger["files"])
        for key in source._ledger.get("inflight", {}):
            allowed.update(
                (source._path(int(key)).name, source._path(int(key)).with_suffix(".pending").name)
            )
        if any(
            path.name not in allowed or not path.is_file() or path.is_symlink()
            for path in source.out.iterdir()
        ):
            raise ValueError("unrecognized or unpublished rolling inventory file")

    def start(self) -> None:
        if self.workers:
            return
        try:
            for _ in range(self.count):
                worker = Producer.start()
                self.workers.append(worker)
                self.source.journal.emit("worker_started", pid=worker.process.pid)
        except BaseException:
            self.stop()
            raise

    def stop(self) -> None:
        workers, self.workers = self.workers, []
        failure: Exception | None = None
        for worker in workers:
            try:
                worker.close()
            except Exception as error:
                failure = error
        if failure is not None:
            raise failure

    def close(self) -> None:
        with self.lock:
            self.stop()

    def fail(self, error: BaseException) -> None:
        source = self.source
        with source._condition:
            source._ledger["failure"] = dict(
                error=str(error), inflight=dict(source._ledger["inflight"])
            )
            source._save()
            source.journal.emit("generation_failed", **source._ledger["failure"])
            source._error = ValueError(str(error))
            source._condition.notify_all()

    def publish(self, worker: Producer, result: dict[str, Any]) -> None:
        source = self.source
        index = worker.index
        if index is None or result.get("index") != index:
            raise ValueError("rolling producer result index mismatch")
        if "error" in result:
            raise ValueError(result["error"])
        spec = source.manifest.tasks[index]
        receipt = result["receipt"]
        if receipt["request_identity"] != spec.identity or receipt["file"] != _file(
            source._path(index)
        ):
            raise ValueError("rolling producer receipt mismatch")
        if receipt["file"]["bytes"] > source.dataset_bytes_upper:
            raise ValueError("rolling encoded file exceeds reserved bytes")
        with source._condition:
            if source._ledger["failure"] is not None:
                raise ValueError("rolling failure is terminal")
            source._ledger["files"][str(index)] = receipt
            del source._ledger["inflight"][str(index)]
            source._save()
            source.journal.emit(
                "produced",
                index=index,
                key=spec.identity,
                stratum=spec.stratum,
                pid=worker.process.pid,
                **{k: v for k, v in result.items() if k != "index"},
            )
            source.metrics["produced"] += 1
            source.metrics["production_seconds"] += result["worker_seconds"]
            source._condition.notify_all()
        worker.index = None

    def run(self, end: int, *, wait_space: bool) -> None:
        source = self.source
        started = time.monotonic()
        with self.lock:
            try:
                while True:
                    with source._condition:
                        if source.closed:
                            if source._ledger["inflight"]:
                                raise ValueError("rolling draw interrupted by close")
                            return
                        for worker in self.workers:
                            if worker.index is not None:
                                continue
                            index = source._next_index()
                            while (
                                str(index) in source._ledger["inflight"]
                                or str(index) in source._ledger["files"]
                            ):
                                index += 1
                            if index >= end or not self.space():
                                break
                            spec = source.manifest.tasks[index]
                            source._ledger["inflight"][str(index)] = dict(
                                index=index, key=spec.identity, error="interrupted draw"
                            )
                            source._save()
                            source.journal.emit(
                                "generation_started",
                                index=index,
                                key=spec.identity,
                                stratum=spec.stratum,
                                request=asdict(spec.request),
                                pid=worker.process.pid,
                                reserved_bytes=len(source._ledger["inflight"])
                                * source.dataset_bytes_upper,
                            )
                            worker.submit(
                                index, spec, source._path(index), source.dataset_bytes_upper
                            )
                            source.metrics["peak_active_workers"] = max(
                                source.metrics["peak_active_workers"],
                                len(source._ledger["inflight"]),
                            )
                        active = [worker for worker in self.workers if worker.index is not None]
                        if not active:
                            if source._next_index() >= end:
                                return
                            if not wait_space:
                                raise ValueError(
                                    "startup inventory blocked; durable checkpoint required"
                                )
                            waiting = time.monotonic()
                            source._condition.wait(timeout=0.05)
                            source.metrics["producer_wait_seconds"] += time.monotonic() - waiting
                            continue
                    for worker in active:
                        result = worker.receive()
                        if result is not None:
                            self.publish(worker, result)
                        elif (
                            worker.index is not None
                            and time.monotonic() - worker.started
                            > source.manifest.tasks[worker.index].request.max_seconds
                        ):
                            raise ValueError(
                                f"rolling draw {worker.index} exceeded request time allowance"
                            )
                    time.sleep(0.005)
            except BaseException as error:
                try:
                    self.fail(error)
                finally:
                    self.stop()
                raise
            finally:
                source.metrics["producer_wall_seconds"] += time.monotonic() - started
