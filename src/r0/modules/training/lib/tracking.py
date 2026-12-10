"""Authoritative append-only attempt records and optional fallible W&B delivery."""

import importlib
import json
import os
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Protocol

from r0.modules.training.lib.contracts import TrainingConfig


class TrackingSink(Protocol):
    def log(self, data: dict[str, object], *, step: int) -> None: ...
    def finish(self) -> None: ...


class Journal:
    def __init__(
        self,
        path: Path,
        config: TrainingConfig,
        run_id: str,
        attempt_id: str,
        sink: TrackingSink | None = None,
    ) -> None:
        self.path, self.run_id, self.attempt_id = path, run_id, attempt_id
        self.sink = sink
        self.buffer: list[dict[str, Any]] = []
        path.parent.mkdir(parents=True, exist_ok=True)
        self.event("attempt_started", config=asdict(config))
        if self.sink is None and config.tracking != "disabled":
            try:
                sdk = importlib.import_module("wandb")
                self.sink = sdk.init(
                    project=config.project,
                    entity=config.entity,
                    id=attempt_id,
                    group=run_id,
                    resume="never",
                    mode=config.tracking,
                    dir=str(path.parent),
                    config=asdict(config),
                    settings=sdk.Settings(init_timeout=10),
                )
            except Exception as error:
                self.event("tracking_failure", error=type(error).__name__, phase="initialization")

    def event(self, event: str, **fields: Any) -> None:
        record = {
            **fields,
            "event": event,
            "run_id": self.run_id,
            "attempt_id": self.attempt_id,
            "timestamp": time.time(),
        }
        with self.path.open("a") as stream:
            stream.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())

    def step(self, record: dict[str, Any]) -> None:
        self.event("step", **record)
        self.buffer.append(record)
        if len(self.buffer) == 10:
            self.flush()

    def flush(self) -> None:
        if not self.buffer:
            return
        last = self.buffer[-1]
        metrics: dict[str, object] = {
            key: last[key] for key in ("step", "tasks", "examples", "learning_rate")
        }
        for name in ("overall_loss", "gradient_norm", "parameter_delta", "seconds"):
            metrics[name] = sum(row[name] for row in self.buffer) / len(self.buffer)
        kinds = {kind for row in self.buffer for kind in row["losses"]}
        for kind in sorted(kinds):
            values = [row["losses"][kind] for row in self.buffer if kind in row["losses"]]
            metrics[f"loss/{kind}"] = sum(values) / len(values)
        self.send(metrics, step=last["step"])
        self.buffer.clear()

    def send(self, data: dict[str, object], *, step: int) -> None:
        if self.sink is not None:
            try:
                self.sink.log(data, step=step)
            except Exception as error:
                self.event("tracking_failure", error=type(error).__name__, phase="delivery")
                self.sink = None

    def finish(self, status: str, step: int) -> None:
        self.flush()
        self.event("attempt_finished", status=status, step=step)
        if self.sink is not None:
            try:
                self.sink.finish()
            except Exception as error:
                self.event("tracking_failure", error=type(error).__name__, phase="finish")
