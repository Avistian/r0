"""Finite compact disk queue with checkpoint-gated reclamation.

One owner and one CPU producer; the caller owns durable learner checkpoints.
"""

import fcntl
import json
import os
import threading
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from r0.modules.delivery.lib.compact import _file, _occupied  # pyright: ignore[reportPrivateUsage]
from r0.modules.delivery.lib.compact_codec import read_episode, write_episode
from r0.modules.delivery.lib.contracts import Manifest, digest
from r0.modules.delivery.lib.events import content_digest
from r0.modules.delivery.lib.rolling_evidence import RollingJournal, write_ledger
from r0.modules.episodes import Episode
from r0.modules.generation import generate_requested_task, task_matches_request


class RollingDeliverySource:
    """Produce exact scheduled draws while consuming a bounded disk inventory.

    ``dataset_bytes_upper`` reserves each encoded task including codec staging.
    ``metadata_bytes`` reserves TWO ledger copies during atomic replacement.
    Generation/decoded episode RAM is additional, not covered by the disk cap.
    A failed or interrupted draw remains terminal and is never silently retried.
    """

    def __init__(
        self,
        manifest: Manifest,
        out: Path,
        *,
        source_revision: str,
        learner_identity: str,
        storage_bytes: int,
        dataset_bytes_upper: int,
        startup_datasets: int,
        batch_datasets: int = 1,
        metadata_bytes: int = 2**20,
        evidence_out: Path | None = None,
    ) -> None:
        values = (
            storage_bytes,
            dataset_bytes_upper,
            startup_datasets,
            batch_datasets,
            metadata_bytes,
        )
        if any(type(value) is not int or value <= 0 for value in values):
            raise ValueError("rolling limits must be positive integers")
        if not source_revision or not learner_identity:
            raise ValueError("source and learner identities are required")
        if len(manifest.tasks) % batch_datasets or startup_datasets % batch_datasets:
            raise ValueError("rolling inventory requires complete batches")
        if startup_datasets > len(manifest.tasks) or startup_datasets < batch_datasets:
            raise ValueError("invalid startup inventory")
        if metadata_bytes + startup_datasets * dataset_bytes_upper > storage_bytes:
            raise ValueError("startup inventory exceeds storage allowance")
        evidence_out = evidence_out or out.with_name(out.name + "-evidence")
        if (
            evidence_out.resolve() == out.resolve()
            or out.resolve() in evidence_out.resolve().parents
            or evidence_out.resolve() in out.resolve().parents
        ):
            raise ValueError("rolling evidence must use a separate, non-nested directory")
        self.evidence_out = evidence_out
        self.manifest, self.out = manifest, out
        self.storage_bytes, self.dataset_bytes_upper = storage_bytes, dataset_bytes_upper
        self.metadata_bytes, self.startup_datasets = metadata_bytes, startup_datasets
        self.batch_datasets = batch_datasets
        self.binding = dict(
            version="rolling-inventory-v1",
            manifest=manifest.identity,
            source_revision=source_revision,
            learner_identity=learner_identity,
            batch_datasets=batch_datasets,
            dataset_bytes_upper=dataset_bytes_upper,
            metadata_bytes=metadata_bytes,
            storage_bytes=storage_bytes,
            startup_datasets=startup_datasets,
        )
        self.journal = RollingJournal(evidence_out, self.identity, self.binding)
        self.out.mkdir(parents=True, exist_ok=True)
        self._owner = (out / "owner.lock").open("a+b")
        try:
            fcntl.flock(self._owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self._owner.close()
            raise ValueError("rolling inventory already has an owner") from None
        self._condition = threading.Condition()
        self._thread: threading.Thread | None = None
        self.closed = False
        self.pending: tuple[Episode, ...] | None = None
        self.measurements: list[dict[str, float | int]] = []
        self.metrics: dict[str, float | int] = dict(
            produced=0,
            production_seconds=0.0,
            producer_wait_seconds=0.0,
            consumer_wait_seconds=0.0,
            read_seconds=0.0,
            peak_disk_bytes=0,
        )
        self._error: Exception | None = None
        self._ledger: dict[str, Any]
        try:
            path = out / "rolling.json"
            if path.exists():
                self._ledger = json.loads(path.read_text())
                if self._ledger["binding"] != self.binding:
                    raise ValueError("rolling inventory identity mismatch")
            else:
                if any(p.name != "owner.lock" for p in out.iterdir()):
                    raise ValueError("cannot adopt unbound rolling inventory")
                self._ledger = dict(binding=self.binding, durable_cursor=0, files={}, failure=None)
                self._save()
            self.cursor = self._ledger["durable_cursor"]
            if type(self.cursor) is not int or not 0 <= self.cursor <= len(manifest.tasks):
                raise ValueError("invalid durable cursor")
            self._needs_restore = self.cursor > 0
            if self._needs_restore:
                checkpoint = self._ledger.get("checkpoint", {})
                checkpoint_path = Path(checkpoint.get("path", ""))
                if not checkpoint_path.is_file() or _file(checkpoint_path) != {
                    key: checkpoint.get(key) for key in ("bytes", "sha256")
                }:
                    raise ValueError("durable learner checkpoint missing or changed")
            self.evidence_out.mkdir(parents=True, exist_ok=True)
            self.journal.emit(
                "opened",
                durable_cursor=self.cursor,
                checkpoint=self._ledger.get("checkpoint"),
                failure=self._ledger["failure"],
            )
            self._reclaim()
            for index in range(self.cursor, len(manifest.tasks)):
                row = self._ledger["files"].get(str(index))
                if row is not None:
                    self._verify(index)
            if _occupied(out) > storage_bytes:
                raise ValueError("rolling inventory exceeds storage allowance")
        except BaseException:
            self._owner.close()
            raise

    @property
    def identity(self) -> str:
        return digest(self.binding)

    def _path(self, index: int) -> Path:
        return self.out / (self.manifest.tasks[index].identity + ".npz")

    def _save(self) -> None:
        peak = write_ledger(self.out, self._ledger, self.metadata_bytes, self.storage_bytes)
        self.metrics["peak_disk_bytes"] = max(self.metrics["peak_disk_bytes"], peak)

    def _verify(self, index: int) -> dict[str, Any]:
        row = self._ledger["files"][str(index)]
        path = self._path(index)
        if not path.is_file() or _file(path) != row["file"]:
            raise ValueError("rolling inventory content mismatch; generation disabled")
        return row

    def _reclaim(self) -> None:
        # Save the durable boundary BEFORE deleting. A crash can leave extra
        # old files, never a published checkpoint that needs deleted data.
        for key in list(self._ledger["files"]):
            if int(key) < self._ledger["durable_cursor"]:
                self.journal.emit(
                    "reclaim_authorized",
                    index=int(key),
                    key=self.manifest.tasks[int(key)].identity,
                    durable_cursor=self._ledger["durable_cursor"],
                    receipt=self._ledger["files"][key],
                )
                self._path(int(key)).unlink(missing_ok=True)
                self._ledger["files"].pop(key)
                self.journal.emit(
                    "reclaimed", index=int(key), key=self.manifest.tasks[int(key)].identity
                )
        self._save()

    def _next_index(self) -> int:
        index = self._ledger["durable_cursor"]
        while str(index) in self._ledger["files"]:
            index += 1
        return index

    def _has_space(self) -> bool:
        # Ledger (including its replacement) is already reserved independently.
        data = sum(p.stat().st_size for p in self.out.iterdir() if p.suffix == ".npz")
        return data + self.dataset_bytes_upper + self.metadata_bytes <= self.storage_bytes

    def _produce(self, index: int) -> None:
        spec = self.manifest.tasks[index]
        with self._condition:
            self._ledger["failure"] = dict(index=index, key=spec.identity, error="interrupted draw")
            self._save()
        self.journal.emit(
            "generation_started",
            index=index,
            key=spec.identity,
            stratum=spec.stratum,
            request=asdict(spec.request),
        )
        started = time.monotonic()
        try:
            item = generate_requested_task(spec.request, spec.request.start)
            if not item.training_eligible or not task_matches_request(item.task, spec.request):
                raise ValueError("rolling generation refused or request mismatch")
            generated = time.monotonic()
            episode = item.task.episode()
            path = self._path(index)
            write_episode(path, episode, available_bytes=self.dataset_bytes_upper)
            with path.open("rb") as handle:
                os.fsync(handle.fileno())
            encoded = time.monotonic()
            file_record, task_content = _file(path), content_digest(item.task)
            hashed = time.monotonic()
            receipt = dict(
                file=file_record,
                source_task_id=episode.source_task_id,
                episode_id=episode.episode_id,
                request_identity=spec.identity,
                task_content=task_content,
            )
            self.journal.emit(
                "produced",
                index=index,
                key=spec.identity,
                stratum=spec.stratum,
                rows=len(episode.context) + len(episode.queries),
                context_rows=len(episode.context),
                features=len(episode.features),
                generation_seconds=generated - started,
                encode_seconds=encoded - generated,
                hash_seconds=hashed - encoded,
                receipt=receipt,
            )
            with self._condition:
                self._ledger["files"][str(index)] = dict(
                    file=file_record,
                    source_task_id=episode.source_task_id,
                    episode_id=episode.episode_id,
                    request_identity=spec.identity,
                    task_content=task_content,
                )
                self._ledger["failure"] = None
                self._save()
                self.metrics["produced"] += 1
                self.metrics["production_seconds"] += time.monotonic() - started
                self._condition.notify_all()
        except Exception as error:
            with self._condition:
                self._ledger["failure"] = dict(index=index, key=spec.identity, error=str(error))
                self._save()
                self.journal.emit(
                    "generation_failed",
                    index=index,
                    key=spec.identity,
                    stratum=spec.stratum,
                    error=str(error),
                    seconds=time.monotonic() - started,
                )
            raise

    def _check(self) -> None:
        if self.closed:
            raise ValueError("rolling source closed")
        if self._error is not None:
            raise ValueError(f"rolling producer failed: {self._error}") from self._error
        if self._ledger["failure"] is not None and self._thread is None:
            raise ValueError(f"rolling draw failed; retry disabled: {self._ledger['failure']}")

    def verify_prepared(self) -> None:
        """Verify startup input without generation, including before resume restore.

        On reopening, cursor is the durable checkpoint cursor. This gate does
        not restore learner state or clear the mandatory restore requirement.
        """
        with self._condition:
            self._check()
            end = min(len(self.manifest.tasks), self.cursor + self.startup_datasets)
            for index in range(self.cursor, end):
                if str(index) not in self._ledger["files"]:
                    raise ValueError("missing rolling startup inventory; prepare on CPU first")
                self._verify(index)

    def prepare(self) -> None:
        """CPU-only synchronous startup prefill; call before GPU allocation."""
        with self._condition:
            self._check()
            if self._thread is not None:
                return
        end = min(len(self.manifest.tasks), self.cursor + self.startup_datasets)
        while self._next_index() < end:
            if not self._has_space():
                raise ValueError("startup inventory blocked; durable checkpoint required")
            self._produce(self._next_index())

    def _run(self) -> None:
        try:
            while True:
                with self._condition:
                    if self.closed:
                        return
                    index = self._next_index()
                    if index == len(self.manifest.tasks):
                        return
                    if not self._has_space():
                        started = time.monotonic()
                        self._condition.wait()
                        self.metrics["producer_wait_seconds"] += time.monotonic() - started
                        continue
                self._produce(index)
        except Exception as error:
            with self._condition:
                self._error = error
                self._condition.notify_all()

    def next_batch(self) -> tuple[Episode, ...]:
        if self.pending is not None:
            raise ValueError("batch awaiting acknowledgement")
        self._check()
        if self._needs_restore:
            raise ValueError("restore the durable learner checkpoint before consumption")
        if self.cursor == len(self.manifest.tasks):
            raise StopIteration
        started = time.monotonic()
        self.prepare()
        with self._condition:
            if self._thread is None:
                self._thread = threading.Thread(
                    target=self._run, name="rolling-producer", daemon=True
                )
                self._thread.start()
            end = self.cursor + self.batch_datasets
            while any(str(index) not in self._ledger["files"] for index in range(self.cursor, end)):
                self._check()
                if not self._has_space() and self._ledger["failure"] is None:
                    raise ValueError(
                        "rolling buffer full; durable checkpoint required before next batch"
                    )
                self._condition.wait()
            ready = time.monotonic()
            episodes: list[Episode] = []
            for index in range(self.cursor, end):
                row = self._verify(index)
                episode = read_episode(self._path(index))
                if (episode.source_task_id, episode.episode_id) != (
                    row["source_task_id"],
                    row["episode_id"],
                ):
                    raise ValueError("rolling episode identity mismatch")
                episodes.append(episode)
            self.pending = tuple(episodes)
            self._started, self._wait = started, time.monotonic() - started
            self.metrics["consumer_wait_seconds"] += ready - started
            self.metrics["read_seconds"] += time.monotonic() - ready
            return self.pending

    def acknowledge(self) -> None:
        if self.pending is None:
            raise ValueError("no pending batch")
        self.measurements.append(
            dict(
                started=self._started,
                finished=time.monotonic(),
                wait_seconds=self._wait,
                datasets=len(self.pending),
                targets=sum(len(e.queries) for e in self.pending),
            )
        )
        self.cursor += len(self.pending)
        self.pending = None

    def state_dict(self) -> dict[str, object]:
        return dict(identity=self.identity, cursor=self.cursor)

    def restore(self, state: dict[str, object]) -> None:
        cursor = state.get("cursor")
        with self._condition:
            if (
                state.get("identity") != self.identity
                or type(cursor) is not int
                or not self._ledger["durable_cursor"] <= cursor <= self._next_index()
                or cursor % self.batch_datasets
            ):
                raise ValueError("rolling checkpoint identity or reclaimed cursor mismatch")
            self.cursor, self.pending = cursor, None
            self._needs_restore = False

    def checkpoint_required(self) -> bool:
        """Whether reclaiming acknowledged input would relieve byte pressure."""
        with self._condition:
            if self.cursor <= self._ledger["durable_cursor"]:
                return False
            missing = sum(
                str(index) not in self._ledger["files"]
                for index in range(
                    self.cursor, min(self.cursor + self.batch_datasets, len(self.manifest.tasks))
                )
            )
            data = sum(p.stat().st_size for p in self.out.glob("*.npz"))
            return not self._has_space() or (
                data + missing * self.dataset_bytes_upper + self.metadata_bytes > self.storage_bytes
            )

    def commit_checkpoint(self, state: dict[str, object], checkpoint_path: Path) -> None:
        """Confirm caller's durably saved learner checkpoint contains this state.

        Caller must atomically save and fsync model, optimizer AND source state
        before calling. The file hash records that assertion, not its semantics.
        Earlier checkpoints become unsupported after this irreversible boundary.
        """
        with self._condition:
            if self._needs_restore:
                raise ValueError("restore the durable learner checkpoint before committing")
            if state != self.state_dict() or self.pending is not None:
                raise ValueError("checkpoint must match acknowledged source state")
            if checkpoint_path.resolve().is_relative_to(self.out.resolve()):
                raise ValueError("learner checkpoint must use separate storage")
            checkpoint = _file(checkpoint_path)
            self._ledger["checkpoint"] = dict(path=str(checkpoint_path.resolve()), **checkpoint)
            self._ledger["durable_cursor"] = self.cursor
            self._save()
            self.journal.emit(
                "durable_checkpoint",
                durable_cursor=self.cursor,
                checkpoint=self._ledger["checkpoint"],
            )
            self._reclaim()
            self._condition.notify_all()

    def close(self) -> None:
        with self._condition:
            self.closed = True
            self._condition.notify_all()
        if self._thread is not None:
            self._thread.join()
        self._owner.close()
