"""Optimizer updates with explicit source acknowledgements and query-only losses."""

import contextlib
import json
import sys
import time
import uuid
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Self

import torch

from r0.modules.episodes import CompactEpisode, Episode
from r0.modules.model import LearnerConfig, TinyLearner, require_finite
from r0.modules.training.lib.budget import Budget
from r0.modules.training.lib.checkpoints import (
    digest,
    environment,
    load_checkpoint,
    resolve_checkpoint,
    save_checkpoint,
    write_json,
)
from r0.modules.training.lib.contracts import (
    DurableTaskSource,
    StepRecord,
    TaskSource,
    TrainingConfig,
)
from r0.modules.training.lib.loss import query_loss
from r0.modules.training.lib.sampling import ControlledSource
from r0.modules.training.lib.step_metrics import PendingStep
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
        _resume_run_id: str | None = None,
    ) -> None:
        self.config, self.out = config, out
        if (out / "run.json").exists():
            saved = json.loads((out / "run.json").read_text())
            if _resume_run_id is None or saved["run_id"] != _resume_run_id:
                raise ValueError("output run identity mismatch; use explicit resume")
        self.budget = budget or Budget(
            out / "budget.json",
            max_steps=config.max_steps,
            max_seconds=config.max_wall_seconds,
            memory_gib=config.max_memory_gib,
        )
        self.source = source or ControlledSource(config.seed, overfit=config.overfit)
        self.rng = torch.Generator().manual_seed(config.seed)
        self.model = TinyLearner(config.model, rng=self.rng).to(config.device)
        self.model.window = config.shape_window
        self.model.microbatch = config.microbatch
        if config.model.execution_profile == "a100-v1":
            self.model.set_activation_checkpointing(
                config.stage_a_peak_gib is None or config.stage_a_peak_gib >= 64
            )
            if config.device == "cuda":
                eager = config.compile_fallback == "eager"
                with contextlib.suppress(OSError):
                    mode = "eager" if eager else "compiling"
                    print(f"stage=training {mode}", file=sys.stderr, flush=True)
                if not eager:
                    self.model.compile_batches(fixed=config.compile_fallback is not None)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
            fused=True,
        )
        self.pending_metrics: list[PendingStep] = []
        self.steps = self.tasks = self.examples = 0
        self.last_checkpoint_time = time.monotonic()
        self.last_checkpoint_step = -1
        self.failed = False
        self.tracking_sink = tracking_sink
        self._journal: Journal | None = None
        self.run_id = _resume_run_id or uuid.uuid4().hex
        self.attempt_id = uuid.uuid4().hex
        self.out.mkdir(parents=True, exist_ok=True)
        if not (out / "run.json").exists():
            write_json(
                out / "run.json",
                {
                    "run_id": self.run_id,
                    "config": asdict(config),
                    "source_identity": self.source.identity,
                },
            )

    def step(self) -> StepRecord:
        """Immediate diagnostics for interactive calls and per-step benchmarks."""
        self._update()
        return self._flush_metrics()[-1]

    def advance(self) -> None:
        """Training loop entry point. Drain diagnostics at progress boundaries."""
        self._update()
        if self.steps % self.config.log_every == 0 or self.steps == self.config.max_steps:
            self._flush_metrics()

    def _flush_metrics(self) -> list[StepRecord]:
        pending = self.pending_metrics
        if not pending:
            return []
        host = torch.cat([p.scalars for p in pending]).cpu()
        values = [float(v) for v in host]
        records: list[StepRecord] = []
        offset = 0
        for item in pending:
            end = offset + len(item.scalars)
            records.append(item.record(values[offset:end]))
            offset = end
        for record in records:
            self.journal.step(asdict(record), started=self._window_started)
        pending.clear()
        return records

    def _update(self) -> None:
        if self.failed or self.steps >= self.config.max_steps:
            raise ValueError("training is failed or step limit reached")
        self.budget.start()
        start = time.monotonic()
        episodes: tuple[Episode | CompactEpisode, ...] = ()
        try:
            if isinstance(self.source, DurableTaskSource) and self.source.checkpoint_required():
                self.checkpoint()
            self.budget.reserve_update()
            learning_rate = self.config.rate_for_update(self.steps + 1)
            for group in self.optimizer.param_groups:
                group["lr"] = learning_rate
            episodes = self.source.next_batch()
            if (
                self.config.stage == "A"
                and not self.model.activation_checkpointing
                and any(
                    not 1024 <= len(e.query_ids) + e.predictor_view().context_count <= 4096
                    for e in episodes
                )
            ):
                raise ValueError("stage A peak qualification covers 1024..4096 rows")
            if any(p.dtype != torch.float32 for p in self.model.parameters()):
                raise ValueError("training requires FP32 parameters")
            self.optimizer.zero_grad(set_to_none=True)
            self.model.train()
            before = [p.detach().clone() for p in self.model.parameters()]
            with torch.autocast(
                device_type=self.config.device,
                dtype=torch.bfloat16,
                enabled=(
                    self.config.device == "cuda"
                    and self.config.model.execution_profile == "a100-v1"
                ),
            ):
                predictions = self.model.forward_batch([e.predictor_view() for e in episodes])
            losses = [query_loss(p, e) for p, e in zip(predictions, episodes, strict=True)]
            loss = torch.stack(losses).mean()
            require_finite(loss, "nonfinite loss")
            loss.backward()  # pyright: ignore[reportUnknownMemberType] -- upstream torch stub
            norm = torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.config.clip_norm,
                error_if_nonfinite=False,
            )
            require_finite(norm, "nonfinite gradient norm")
            self.optimizer.step()  # pyright: ignore[reportUnknownMemberType] -- upstream torch stub
            delta = (
                torch.stack(
                    [
                        (p.detach() - b).square().sum()
                        for p, b in zip(self.model.parameters(), before, strict=True)
                    ]
                )
                .sum()
                .sqrt()
            )
            require_finite(delta, "nonfinite updated parameters")
            self.source.acknowledge()
        except Exception as error:
            self.failed = True
            self.journal.event(
                "update_failed",
                error=str(error),
                step=self.steps,
                task_ids=[e.episode_id for e in episodes],
            )
            write_json(
                self.trace_path.parent / "failed-update.json",
                {
                    "error": str(error),
                    "completed_steps": self.steps,
                    "episodes": [
                        e.diagnostic_document() if isinstance(e, CompactEpisode) else asdict(e)
                        for e in episodes
                    ],
                    "source": self.source.state_dict(),
                },
            )
            self.budget.pause()
            raise
        self.budget.pause()
        self.steps += 1
        self.tasks += len(episodes)
        self.examples += sum(len(e.query_ids) for e in episodes)
        if not self.pending_metrics:
            self._window_started = start
        self.pending_metrics.append(
            PendingStep(
                self.steps,
                self.tasks,
                self.examples,
                tuple(e.episode_id for e in episodes),
                tuple(e.task_type for e in episodes),
                learning_rate,
                time.monotonic() - start,
                torch.stack([loss, norm, delta, *losses]).detach(),
            )
        )

    @property
    def trace_path(self) -> Path:
        return self.out / "attempts" / self.attempt_id / "trace.jsonl"

    @property
    def journal(self) -> Journal:
        if self._journal is None:
            self._journal = Journal(
                self.trace_path,
                self.config,
                self.run_id,
                self.attempt_id,
                self.tracking_sink,
                source_identity=self.source.identity,
            )
        return self._journal

    def finish(self, status: str = "COMPLETED") -> None:
        self._flush_metrics()
        self.journal.finish(status, self.steps)
        self.source.close()

    def checkpoint(self) -> Path:
        self._flush_metrics()
        if self.failed:
            raise ValueError("cannot checkpoint a failed update")
        source_state = self.source.state_dict()
        result = save_checkpoint(
            self.out / "checkpoints",
            {
                "config": asdict(self.config),
                "environment": environment(self.config.device),
                "model": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "rng": self.rng.get_state(),
                "source": source_state,
                "steps": self.steps,
                "tasks": self.tasks,
                "examples": self.examples,
                "run_id": self.run_id,
                "budget_identity": self.budget.read()["identity"],
                "attempt_id": self.attempt_id,
            },
        )

        if isinstance(self.source, DurableTaskSource):
            self.source.commit_checkpoint(source_state, result / "manifest.json")
        self.last_checkpoint_time = time.monotonic()
        self.last_checkpoint_step = self.steps
        sha = digest(result / "manifest.json")
        self.journal.event("checkpoint", step=self.steps, path=str(result), sha256=sha)
        self.journal.summary({"checkpoint_sha256": sha, "checkpoint_step": self.steps})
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
        only_load_model: bool = False,
        config: TrainingConfig | None = None,
    ) -> Self:
        """Continue a run or initialize a fresh stage from its verified weights."""
        if type(only_load_model) is not bool or (config is not None and not only_load_model):
            raise ValueError("a new config requires only_load_model=True")
        checkpoint, rejected = resolve_checkpoint(checkpoint)
        if not only_load_model and budget is None and not (out / "budget.json").exists():
            raise ValueError("resume requires the persisted execution budget")
        state = load_checkpoint(checkpoint)
        values: dict[str, Any] = dict(state["config"])
        values["model"] = LearnerConfig(**values["model"])
        saved = TrainingConfig(**values)
        config = config or saved
        previous = environment(device or config.device)
        saved_environment = state["environment"]
        ignored: set[str] = {"device", "device_name"} if device is not None else set()
        if any(
            previous[key] != value for key, value in saved_environment.items() if key not in ignored
        ):
            raise ValueError("checkpoint source/environment mismatch")
        if device is not None:
            config = replace(config, device=device)
        if only_load_model:
            # Packing limits may grow across stages. Even same-shaped tensors require
            # identical model semantics (e.g. number of attention heads).
            if config.model != replace(
                saved.model,
                max_context=config.model.max_context,
                max_queries=config.model.max_queries,
            ):
                raise ValueError("stage model architecture differs from checkpoint")
            trainer = cls(config, out, source=source, budget=budget)
            trainer.model.load_state_dict(state["model"], strict=True)
            trainer.journal.event(
                "stage_initialized",
                parent_run_id=state["run_id"],
                parent_step=state["steps"],
                checkpoint=str(checkpoint),
                sha256=digest(checkpoint / "manifest.json"),
                rejected=rejected,
            )
            return trainer
        restored_budget = budget or Budget(
            out / "budget.json",
            max_steps=config.max_steps,
            max_seconds=config.max_wall_seconds,
            memory_gib=config.max_memory_gib,
            require_existing=True,
        )
        if state["budget_identity"] != restored_budget.read()["identity"]:
            raise ValueError("checkpoint budget identity differs from destination")
        trainer = cls(
            config, out, source=source, budget=restored_budget, _resume_run_id=state["run_id"]
        )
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
        sha = digest(checkpoint / "manifest.json")
        trainer.journal.summary({"previous_attempt": state["attempt_id"], "resume_sha256": sha})
        trainer.journal.event(
            "resumed",
            sha256=sha,
            step=trainer.steps,
            checkpoint=str(checkpoint),
            previous_attempt=state["attempt_id"],
            same_device=previous == saved_environment,
        )
        return trainer
