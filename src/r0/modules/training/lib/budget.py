"""Durable active-time leases and physical update accounting across interruptions."""

import fcntl
import json
import os
import threading
import time
import uuid
from pathlib import Path
from typing import Any, TextIO

from r0.modules.training.lib.checkpoints import write_json

_STOP = threading.Event()


def request_stop() -> None:
    """The supervised worker requests a checkpoint at the next safe update boundary."""
    _STOP.set()


def memory_bytes(pid: int | None = None) -> int:
    """Linux resident bytes for the training process and descendants."""
    selected = os.getpid() if pid is None else pid
    try:
        pages = int(Path(f"/proc/{selected}/statm").read_text().split()[1])
        children = Path(f"/proc/{selected}/task/{selected}/children").read_text().split()
        return pages * os.sysconf("SC_PAGE_SIZE") + sum(
            memory_bytes(int(child)) for child in children
        )
    except (FileNotFoundError, ProcessLookupError):
        if pid is None:
            raise ValueError("process memory measurement unavailable") from None
        return 0


class Budget:
    """A five-second lease bounds unknown work, never disconnected downtime.

    CLI supervision kills a worker whose heartbeat lease expires. All in-process
    accounting shares a lock; a file lock rejects concurrent budget owners.
    """

    def __init__(
        self,
        path: Path,
        *,
        max_steps: int,
        max_seconds: float,
        memory_gib: float,
        require_existing: bool = False,
    ) -> None:
        self.path, self.depth = path, 0
        self.owner_token = os.environ.get("R0_TRAIN_WORKER_ID", uuid.uuid4().hex)
        self.stop_requested = False
        self.limits = {
            "steps": max_steps,
            "seconds": max_seconds,
            "memory_bytes": int(memory_gib * 2**30),
        }
        self.lock = threading.RLock()
        self.done = threading.Event()
        self.thread: threading.Thread | None = None
        self.owner: TextIO | None = None
        self.last_tick = time.monotonic()
        self.heartbeat_error: str | None = None
        path.parent.mkdir(parents=True, exist_ok=True)
        if not require_existing and not path.exists():
            self._write(
                {
                    "version": 2,
                    "identity": uuid.uuid4().hex,
                    "limits": self.limits,
                    "updates": 0,
                    "seconds": 0.0,
                    "active_since": None,
                    "owner_token": None,
                    "reserved_seconds": 0.0,
                    "unknown_seconds_charged": 0.0,
                    "peak_memory_bytes": 0,
                }
            )
        self.read()

    def read(self) -> dict[str, Any]:
        value = json.loads(self.path.read_text())
        if (
            value.get("version") != 2
            or value.get("limits") != self.limits
            or not value.get("identity")
        ):
            raise ValueError("budget identity/limits mismatch; cannot reset allowance")
        return value

    def _write(self, value: dict[str, Any]) -> None:
        temporary = self.path.with_suffix(".pending")
        write_json(temporary, value)
        temporary.replace(self.path)

    def _tick(self) -> None:
        value = self.read()
        now = time.monotonic()
        value["seconds"] += max(0.0, now - self.last_tick)
        self.last_tick = now
        value["active_since"] = time.time()
        value["owner_token"] = self.owner_token
        value["reserved_seconds"] = min(5.0, max(0.0, self.limits["seconds"] - value["seconds"]))
        value["peak_memory_bytes"] = max(value["peak_memory_bytes"], memory_bytes())
        self._write(value)

    def _heartbeat(self) -> None:
        while not self.done.wait(1.0):
            try:
                with self.lock:
                    if self.done.is_set() or not self.depth:
                        return
                    self._tick()
            except Exception as error:
                self.heartbeat_error = str(error)
                return

    def check(self) -> dict[str, Any]:
        with self.lock:
            if self.heartbeat_error:
                raise ValueError(f"budget heartbeat failed: {self.heartbeat_error}")
            value = self.read()
            pending = max(0.0, time.monotonic() - self.last_tick) if self.depth else 0.0
            if value["seconds"] + pending >= self.limits["seconds"]:
                raise ValueError("wall-time budget exhausted")
            if memory_bytes() > self.limits["memory_bytes"]:
                raise ValueError("host-memory budget exhausted")
            return value

    def request_stop(self) -> None:
        self.stop_requested = True

    def stopping(self) -> bool:
        value = self.check()
        elapsed = max(0.0, time.monotonic() - self.last_tick) if self.depth else 0.0
        margin = min(10.0, self.limits["seconds"] * 0.1)
        return (
            self.stop_requested
            or _STOP.is_set()
            or self.limits["seconds"] - value["seconds"] - elapsed <= margin
        )

    def start(self) -> None:
        with self.lock:
            self.check()
            if self.depth:
                self.depth += 1
                return
            self.owner = self.path.with_suffix(".lock").open("a")
            try:
                fcntl.flock(self.owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                self.owner.close()
                self.owner = None
                raise ValueError("budget already has an active execution owner") from None
            value = self.read()
            if value["active_since"] is not None:
                # Charge only the last reserved active-time interval, never offline duration.
                value["seconds"] += value["reserved_seconds"]
                value["unknown_seconds_charged"] += value["reserved_seconds"]
            self.last_tick, self.depth = time.monotonic(), 1
            value["active_since"] = time.time()
            value["owner_token"] = self.owner_token
            value["reserved_seconds"] = min(
                5.0, max(0.0, self.limits["seconds"] - value["seconds"])
            )
            self._write(value)
            self.done.clear()
            self.thread = threading.Thread(target=self._heartbeat, daemon=True)
            self.thread.start()

    def reserve_update(self) -> None:
        with self.lock:
            value = self.check()
            if value["updates"] >= self.limits["steps"]:
                raise ValueError("optimizer execution budget exhausted")
            value["updates"] += 1
            self._write(value)

    def pause(self) -> None:
        with self.lock:
            self.depth = max(0, self.depth - 1)
            if self.depth:
                return
            self.done.set()
            self._tick()
            value = self.read()
            value["active_since"], value["reserved_seconds"] = None, 0.0
            value["owner_token"] = None
            self._write(value)
            if self.owner is not None:
                fcntl.flock(self.owner, fcntl.LOCK_UN)
                self.owner.close()
                self.owner = None
        if self.thread is not None:
            self.thread.join(timeout=2)

    def settle_supervision(
        self, *, minimum_seconds: float, peak_memory: int, identity: str
    ) -> None:
        """After worker exit, include import/startup/teardown without double counting."""
        with self.path.with_suffix(".lock").open("a") as owner:
            try:
                fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise ValueError("cannot settle an actively owned budget") from None
            value = self.read()
            if value["identity"] != identity:
                raise ValueError("supervisor budget identity mismatch")
            value["seconds"] = max(value["seconds"], minimum_seconds)
            value["peak_memory_bytes"] = max(value["peak_memory_bytes"], peak_memory)
            value["active_since"], value["reserved_seconds"] = None, 0.0
            value["owner_token"] = None
            self._write(value)
