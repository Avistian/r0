"""Spawned compact producers: no ledger or learner-checkpoint authority."""

import contextlib
import multiprocessing as mp
import os
import signal
import time
from dataclasses import dataclass
from multiprocessing.connection import Connection
from multiprocessing.process import BaseProcess
from pathlib import Path
from typing import Any

from r0.modules.delivery.lib.compact import _file  # pyright: ignore[reportPrivateUsage]
from r0.modules.delivery.lib.compact_codec import write_episode
from r0.modules.delivery.lib.contracts import TaskSpec
from r0.modules.delivery.lib.events import content_digest
from r0.modules.generation import generate_requested_task, task_matches_request


def _generate(connection: Connection, supervisor: int) -> None:
    import torch

    torch.set_num_threads(1)
    connection.send({"ready": supervisor})
    try:
        while True:
            task = connection.recv()
            if task is None:
                return
            index, spec, path, allowance = task
            started = time.monotonic()
            try:
                item = generate_requested_task(spec.request, spec.request.start)
                if not item.training_eligible or not task_matches_request(item.task, spec.request):
                    raise ValueError("rolling generation refused or request mismatch")
                generated = time.monotonic()
                episode = item.task.episode()
                write_episode(path, episode, available_bytes=allowance)
                with path.open("rb") as handle:
                    os.fsync(handle.fileno())
                encoded = time.monotonic()
                receipt = dict(
                    file=_file(path),
                    source_task_id=episode.source_task_id,
                    episode_id=episode.episode_id,
                    request_identity=spec.identity,
                    task_content=content_digest(item.task),
                )
                connection.send(
                    dict(
                        index=index,
                        receipt=receipt,
                        rows=episode.row_count,
                        context_rows=episode.context_count,
                        features=len(episode.features),
                        generation_seconds=generated - started,
                        encode_seconds=encoded - generated,
                        hash_seconds=time.monotonic() - encoded,
                        worker_seconds=time.monotonic() - started,
                        execution_pid=os.getpid(),
                        worker_started=started,
                        worker_finished=time.monotonic(),
                    )
                )
            except BaseException as error:
                connection.send(dict(index=index, error=f"{type(error).__name__}: {error}"))
                return
    except (EOFError, BrokenPipeError):
        return
    finally:
        connection.close()


def _worker(connection: Connection, owner: int) -> None:
    # A lightweight supervisor stays responsive even if generation holds the GIL.
    # It owns the session and kills its entire group if its owner dies abruptly.
    os.setsid()
    for name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[name] = "1"
    child = mp.get_context("spawn").Process(target=_generate, args=(connection, os.getpid()))
    child.start()
    connection.close()
    while child.is_alive() and os.getppid() == owner:
        child.join(timeout=0.1)
    os.killpg(os.getpid(), signal.SIGKILL)


@dataclass
class Producer:
    process: BaseProcess
    connection: Connection
    ready: bool = False
    index: int | None = None
    started: float = 0.0

    @classmethod
    def start(cls) -> "Producer":
        parent, child = mp.get_context("spawn").Pipe()
        process = mp.get_context("spawn").Process(target=_worker, args=(child, os.getpid()))
        worker = cls(process, parent)
        try:
            process.start()
            child.close()
            if not parent.poll(60):
                raise ValueError("rolling producer startup timed out")
            if parent.recv() != {"ready": process.pid}:
                raise ValueError("rolling producer startup identity mismatch")
            worker.ready = True
            return worker
        except BaseException:
            child.close()
            worker.close()
            raise

    def submit(self, index: int, spec: TaskSpec, path: Path, allowance: int) -> None:
        self.index, self.started = index, time.monotonic()
        self.connection.send((index, spec, path, allowance))

    def receive(self) -> dict[str, Any] | None:
        if self.connection.poll():
            try:
                return self.connection.recv()
            except EOFError as error:
                raise ValueError("rolling producer exited without a result") from error
        if not self.process.is_alive():
            raise ValueError("rolling producer exited without a result")
        return None

    def close(self) -> None:
        # Kill the group even after its leader exits, so children cannot survive.
        if self.process.pid is not None:
            with contextlib.suppress(ProcessLookupError):
                if self.ready or os.getpgid(self.process.pid) == self.process.pid:
                    os.killpg(self.process.pid, signal.SIGKILL)
                elif self.process.is_alive():
                    self.process.kill()
            self.process.join(timeout=5)
            if self.process.is_alive():
                raise RuntimeError("rolling producer did not terminate")
            self.process.close()
        self.connection.close()
