"""Bounded training invocation shared by the CLI and notebook."""

import time
from pathlib import Path
from typing import Any

import torch

from r0.modules.training.lib.budget import Budget
from r0.modules.training.lib.contracts import TaskSource, TrainingConfig
from r0.modules.training.lib.report import write_report
from r0.modules.training.lib.trainer import Trainer


def prepare_device(config: TrainingConfig) -> None:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if config.device == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA requested but unavailable; no silent CPU fallback")
        torch.cuda.set_per_process_memory_fraction(0.75)  # pyright: ignore[reportUnknownMemberType]
        torch.cuda.reset_peak_memory_stats()


def run_training(
    config: TrainingConfig,
    out: Path,
    *,
    resume: Path | None = None,
    only_load_model: bool = False,
    source: TaskSource | None = None,
    budget: Budget | None = None,
    stop_after: int | None = None,
) -> dict[str, Any]:
    """PASS here means bounded updates completed, never full learning acceptance."""
    if type(only_load_model) is not bool or (only_load_model and resume is None):
        raise ValueError("only_load_model requires a checkpoint")
    prepare_device(config)
    if resume is None and (out / "run.json").exists():
        raise ValueError(
            "output already identifies a run; use explicit resume or a fresh directory"
        )
    trainer = (
        Trainer(config, out, source=source, budget=budget)
        if resume is None
        else Trainer.resume(
            resume,
            out,
            source=source,
            budget=budget,
            device=config.device,
            only_load_model=only_load_model,
            config=config if only_load_model else None,
        )
    )
    if trainer.config != config:
        raise ValueError("resume config changed; start a new run instead")
    result: dict[str, Any] = {
        "status": "INCOMPLETE",
        "learning_acceptance": "NOT_RUN",
        "run_id": trainer.run_id,
        "attempt_id": trainer.attempt_id,
    }
    target = config.max_steps if stop_after is None else min(config.max_steps, stop_after)
    last_time, last_step = time.monotonic(), trainer.steps
    checkpoint: Path | None = None if only_load_model else resume
    trainer.budget.start()
    try:
        if checkpoint is None:
            checkpoint = trainer.checkpoint()
        while trainer.steps < target:
            if trainer.budget.stopping():
                checkpoint = trainer.checkpoint()
                raise ValueError("budget orderly stop before deadline")
            if config.device == "cuda":
                trainer.advance()
            else:
                trainer.step()
            if (
                trainer.steps - last_step >= config.checkpoint_steps
                or time.monotonic() - last_time >= config.checkpoint_seconds
            ):
                checkpoint = trainer.checkpoint()
                last_time, last_step = time.monotonic(), trainer.steps
        trainer.budget.check()
        if trainer.steps != last_step:
            checkpoint = trainer.checkpoint()
        result["status"] = "PASS"
    except (ValueError, RuntimeError, OSError, StopIteration) as error:
        result["reason"] = str(error)
        result["status"] = "INCOMPLETE" if "budget" in str(error) else "FAIL"
        trainer.journal.event(
            "stopped", status=result["status"], error=str(error), step=trainer.steps
        )
    finally:
        trainer.finish(result["status"])
        trainer.budget.pause()
    result.update(
        steps=trainer.steps,
        tasks=trainer.tasks,
        examples=trainer.examples,
        checkpoint=None if checkpoint is None else str(checkpoint),
        budget=trainer.budget.read(),
        gpu_peak_bytes=torch.cuda.max_memory_allocated() if config.device == "cuda" else None,
    )
    write_report(out, result)
    return result
