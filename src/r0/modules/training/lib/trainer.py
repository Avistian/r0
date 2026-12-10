"""Optimizer updates with explicit source acknowledgements and query-only losses."""

import time
import uuid
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Self

import torch

from r0.modules.model import LearnerConfig, TinyLearner
from r0.modules.training.lib.budget import Budget
from r0.modules.training.lib.checkpoints import (
    environment,
    load_checkpoint,
    resolve_checkpoint,
    save_checkpoint,
)
from r0.modules.training.lib.contracts import StepRecord, TaskSource, TrainingConfig
from r0.modules.training.lib.loss import query_loss
from r0.modules.training.lib.sampling import ControlledSource
from r0.modules.training.lib.tracking import Journal, TrackingSink


class Trainer:
    def __init__(
        self,
        config: TrainingConfig,
        out: Path,
        *,
        source: TaskSource | None = None,
        budget: Budget | None = None,
        tracking_sink: TrackingSink | None = None,
    ) -> None:
        self.config, self.out = config, out
        self.budget = budget or Budget(
            out / "budget.json",
            max_steps=config.max_steps,
            max_seconds=config.max_wall_seconds,
            memory_gib=config.max_memory_gib,
        )
        self.source = source or ControlledSource(config.seed, overfit=config.overfit)
        self.rng = torch.Generator().manual_seed(config.seed)
        self.model = TinyLearner(config.model, rng=self.rng).to(config.device)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
        self.steps = self.tasks = self.examples = 0
        self.failed = False
        self.tracking_sink = tracking_sink
        self._journal: Journal | None = None
        self.run_id = uuid.uuid4().hex
        self.attempt_id = uuid.uuid4().hex
        self.out.mkdir(parents=True, exist_ok=True)

    def step(self) -> StepRecord:
        if self.failed or self.steps >= self.config.max_steps:
            raise ValueError("training is failed or step limit reached")
        self.budget.start()
        self.budget.reserve_update()
        start = time.monotonic()
        episodes = self.source.next_batch()
        self.optimizer.zero_grad(set_to_none=True)
        self.model.train()
        before = [p.detach().clone() for p in self.model.parameters()]
        try:
            losses = [query_loss(self.model(e.predictor_view()), e) for e in episodes]
            loss = torch.stack(losses).mean()
            if not bool(torch.isfinite(loss)):
                raise ValueError("nonfinite loss")
            loss.backward()  # pyright: ignore[reportUnknownMemberType] -- upstream torch stub
            norm = torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.config.clip_norm,
                error_if_nonfinite=True,
            )
            self.optimizer.step()  # pyright: ignore[reportUnknownMemberType] -- upstream torch stub
            if any(not bool(torch.isfinite(p).all()) for p in self.model.parameters()):
                raise ValueError("nonfinite updated parameters")
            self.source.acknowledge()
        except Exception:
            self.failed = True
            self.budget.pause()
            raise
        delta = (
            sum(
                float((p.detach() - b).square().sum())
                for p, b in zip(self.model.parameters(), before, strict=True)
            )
            ** 0.5
        )
        self.budget.pause()
        self.steps += 1
        self.tasks += len(episodes)
        self.examples += sum(len(e.queries) for e in episodes)
        record = StepRecord(
            self.steps,
            self.tasks,
            self.examples,
            tuple(e.episode_id for e in episodes),
            {e.task_type: float(loss.detach()) for e, loss in zip(episodes, losses, strict=True)},
            float(norm),
            delta,
            self.config.learning_rate,
            time.monotonic() - start,
        )

        self.journal.step(asdict(record))
        return record

    @property
    def trace_path(self) -> Path:
        return self.out / "attempts" / self.attempt_id / "trace.jsonl"

    @property
    def journal(self) -> Journal:
        if self._journal is None:
            self._journal = Journal(
                self.trace_path, self.config, self.run_id, self.attempt_id, self.tracking_sink
            )
        return self._journal

    def finish(self, status: str = "COMPLETED") -> None:
        self.journal.finish(status, self.steps)
        self.source.close()

    def checkpoint(self) -> Path:
        if self.failed:
            raise ValueError("cannot checkpoint a failed update")
        result = save_checkpoint(
            self.out / "checkpoints",
            {
                "config": asdict(self.config),
                "environment": environment(self.config.device),
                "model": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "rng": self.rng.get_state(),
                "source": self.source.state_dict(),
                "steps": self.steps,
                "tasks": self.tasks,
                "examples": self.examples,
                "run_id": self.run_id,
                "attempt_id": self.attempt_id,
            },
        )

        self.journal.event("checkpoint", step=self.steps, path=str(result))
        self.journal.send({"checkpoint": str(result)}, step=self.steps)
        return result

    @classmethod
    def resume(
        cls,
        checkpoint: Path,
        out: Path,
        *,
        source: TaskSource | None = None,
        device: str | None = None,
        budget: Budget | None = None,
    ) -> Self:
        checkpoint, rejected = resolve_checkpoint(checkpoint)
        if budget is None and not (out / "budget.json").exists():
            raise ValueError("resume requires the persisted execution budget")
        state = load_checkpoint(checkpoint)
        values: dict[str, Any] = dict(state["config"])
        values["model"] = LearnerConfig(**values["model"])
        config = TrainingConfig(**values)
        previous = environment(device or config.device)
        saved_environment = state["environment"]
        ignored: set[str] = {"device", "device_name"} if device is not None else set()
        if any(
            previous[key] != value for key, value in saved_environment.items() if key not in ignored
        ):
            raise ValueError("checkpoint source/environment mismatch")
        if device is not None:
            config = replace(config, device=device)
        trainer = cls(config, out, source=source, budget=budget)
        trainer.model.load_state_dict(state["model"], strict=True)
        trainer.optimizer.load_state_dict(state["optimizer"])
        trainer.rng.set_state(state["rng"])
        trainer.source.restore(state["source"])
        trainer.steps, trainer.tasks, trainer.examples = (
            state["steps"],
            state["tasks"],
            state["examples"],
        )
        trainer.run_id = state["run_id"]
        if rejected:
            trainer.journal.event(
                "checkpoint_fallback", rejected=rejected, selected=str(checkpoint)
            )
        trainer.journal.event(
            "resumed",
            step=trainer.steps,
            checkpoint=str(checkpoint),
            previous_attempt=state["attempt_id"],
            same_device=previous == saved_environment,
        )
        return trainer
