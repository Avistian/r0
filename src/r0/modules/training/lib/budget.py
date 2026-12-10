"""Durable execution accounting, separate from recoverable optimizer progress."""

import json
import os
import time
from pathlib import Path
from typing import Any

from r0.modules.training.lib.checkpoints import write_json


def memory_bytes() -> int:
    """Current resident memory for this Linux process and its descendants."""

    def resident(pid: int) -> int:
        try:
            pages = int(Path(f"/proc/{pid}/statm").read_text().split()[1])
            children = Path(f"/proc/{pid}/task/{pid}/children").read_text().split()
            return pages * os.sysconf("SC_PAGE_SIZE") + sum(
                resident(int(child)) for child in children
            )
        except FileNotFoundError:
            return 0

    return resident(os.getpid())


class Budget:
    def __init__(
        self, path: Path, *, max_steps: int, max_seconds: float, memory_gib: float
    ) -> None:
        self.path = path
        self.depth = 0
        self.limits = {
            "steps": max_steps,
            "seconds": max_seconds,
            "memory_bytes": int(memory_gib * 2**30),
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            self.read()
        else:
            self._write(
                {
                    "version": 1,
                    "limits": self.limits,
                    "updates": 0,
                    "seconds": 0.0,
                    "active_since": None,
                    "peak_memory_bytes": 0,
                }
            )

    def read(self) -> dict[str, Any]:
        value = json.loads(self.path.read_text())
        if value.get("version") != 1 or value.get("limits") != self.limits:
            raise ValueError("budget identity/limits mismatch; cannot reset allowance")
        return value

    def _write(self, value: dict[str, Any]) -> None:
        temporary = self.path.with_suffix(".pending")
        write_json(temporary, value)
        temporary.replace(self.path)

    def check(self) -> dict[str, Any]:
        value = self.read()
        active = value["active_since"]
        elapsed = max(0.0, time.time() - active) if active is not None else 0.0
        if value["seconds"] + elapsed >= self.limits["seconds"]:
            raise ValueError("wall-time budget exhausted")
        if memory_bytes() > self.limits["memory_bytes"]:
            raise ValueError("host-memory budget exhausted")
        return value

    def start(self) -> None:
        if self.depth:
            self.depth += 1
            self.check()
            return
        value = self.check()
        self.depth = 1
        if value["active_since"] is not None:
            # After an interrupted process conservatively charge the unrecorded interval.
            value["seconds"] += max(0.0, time.time() - value["active_since"])
        value["active_since"] = time.time()
        self._write(value)

    def reserve_update(self) -> None:
        value = self.check()
        if value["updates"] >= self.limits["steps"]:
            raise ValueError("optimizer execution budget exhausted")
        value["updates"] += 1
        self._write(value)

    def pause(self) -> None:
        self.depth = max(0, self.depth - 1)
        if self.depth:
            return
        value = self.read()
        if value["active_since"] is not None:
            value["seconds"] += max(0.0, time.time() - value["active_since"])
        value["active_since"] = None
        value["peak_memory_bytes"] = max(value["peak_memory_bytes"], memory_bytes())
        self._write(value)
