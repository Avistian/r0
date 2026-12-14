"""Authoritative append-only attempt records and optional fallible W&B delivery."""

import importlib
import json
import os
import sys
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
        *,
        source_identity: str,
    ) -> None:
        self.path, self.run_id, self.attempt_id = path, run_id, attempt_id
        self.limit, self.interval = config.max_steps, config.log_every
        self.window_start = 0.0
        self.window_tasks = 0
        self.window_loss = 0.0
        self.window_steps = 0
        self.progress_label = ""
        self.sink = sink
        self.buffer: list[dict[str, Any]] = []
        path.parent.mkdir(parents=True, exist_ok=True)
        metadata = {
            **asdict(config),
            "source_identity": source_identity,
            "run_id": run_id,
            "attempt_id": attempt_id,
        }
        self.event("attempt_started", config=asdict(config), source_identity=source_identity)
        if self.sink is None and config.tracking != "disabled":
            try:
                if config.tracking != "offline" or config.project != "r0":
                    raise ValueError("private r0 offline tracking only")
                sdk = importlib.import_module("wandb")
                self.sink = sdk.init(
                    project=config.project,
                    entity=config.entity,
                    id=attempt_id,
                    group=run_id,
                    resume="never",
                    mode=config.tracking,
                    dir=str(path.parent),
                    config=metadata,
                    settings=sdk.Settings(
                        init_timeout=10,
                        disable_git=True,
                        save_code=False,
                        console="off",
                        x_disable_stats=True,
                    ),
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

    def step(self, record: dict[str, Any], *, started: float | None = None) -> None:
        self.event("step", **record)
        if self.window_steps == 0:
            self.window_start = (
                started if started is not None else time.monotonic() - record["seconds"]
            )
        self.window_steps += 1
        self.window_tasks += len(record["task_ids"])
        self.window_loss += record["overall_loss"]
        if record["step"] % self.interval == 0 or record["step"] == self.limit:
            elapsed = max(time.monotonic() - self.window_start, 1e-9)
            unit = "tables" if self.progress_label else "tasks"
            line = self.progress_label + (
                f"train step={record['step']}/{self.limit} "
                f"loss={self.window_loss / self.window_steps:.6g} lr={record['learning_rate']:.4g} "
                f"grad={record['gradient_norm']:.4g} tasks={record['tasks']} "
                f"{unit}/s={self.window_tasks / elapsed:.2f} "
                f"steps/s={self.window_steps / elapsed:.2f} "
                f"attempt={self.attempt_id[:8]}"
            )
            try:
                print(line, file=sys.stderr, flush=True)
            except OSError as error:
                self.event("tracking_failure", error=type(error).__name__, phase="progress")
            self.window_loss = 0.0
            self.window_steps = self.window_tasks = 0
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

    def summary(self, fields: dict[str, object]) -> None:
        if self.sink is not None and hasattr(self.sink, "summary"):
            try:
                summary: Any = getattr(self.sink, "summary", None)
                summary.update(fields)
            except Exception as error:
                self.event("tracking_failure", error=type(error).__name__, phase="summary")

    def finish(self, status: str, step: int) -> None:
        self.flush()
        self.summary({"status": status, "final_step": step})
        self.event("attempt_finished", status=status, step=step)
        if self.sink is not None:
            try:
                self.sink.finish()
            except Exception as error:
                self.event("tracking_failure", error=type(error).__name__, phase="finish")
