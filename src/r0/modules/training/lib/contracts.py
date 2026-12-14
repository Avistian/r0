"""Bounded training configuration and observable progress."""

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Protocol, runtime_checkable

from r0.modules.episodes import CompactEpisode, Episode
from r0.modules.model import LearnerConfig

VerificationProfile = Literal["cpu", "colab", "cpu-v2", "colab-v2"]


@dataclass(frozen=True)
class TrainingConfig:
    seed: int = 32
    max_steps: int = 256
    max_wall_seconds: float = 300.0
    max_memory_gib: float = 2.0
    device: str = "cpu"
    learning_rate: float = 0.001
    learning_rate_schedule: Literal["constant", "linear-cooldown", "warmup-cosine"] = "constant"
    weight_decay: float = 0.01
    clip_norm: float = 1.0
    checkpoint_steps: int = 25
    checkpoint_seconds: float = 60.0
    tracking: Literal["disabled", "offline", "online"] = "offline"
    project: str = "r0"
    entity: str | None = None
    overfit: bool = False
    model: LearnerConfig = field(default_factory=LearnerConfig)
    log_every: int = 10
    warmup_updates: int = 0
    final_fraction: float = 0.1
    stage: str | None = None
    stage_a_peak_gib: float | None = None
    shape_window: int = 32
    microbatch: int = 32
    compile_fallback: str | None = None

    def __post_init__(self) -> None:
        for name in ("seed", "max_steps", "checkpoint_steps", "log_every"):
            value = getattr(self, name)
            if type(value) is not int or value < (0 if name == "seed" else 1):
                raise ValueError(f"{name} must be a bounded nonnegative integer")
        for name in (
            "max_wall_seconds",
            "max_memory_gib",
            "learning_rate",
            "clip_norm",
            "checkpoint_seconds",
        ):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("weight_decay must be finite and nonnegative")
        if self.learning_rate_schedule not in ("constant", "linear-cooldown", "warmup-cosine"):
            raise ValueError("unknown learning-rate schedule")
        if type(self.warmup_updates) is not int or (
            not 1 <= self.warmup_updates < self.max_steps
            if self.learning_rate_schedule == "warmup-cosine"
            else self.warmup_updates != 0
        ):
            raise ValueError("warmup_updates must leave room for decay and requires warmup-cosine")
        if type(self.final_fraction) not in (int, float) or not 0 <= self.final_fraction <= 1:
            raise ValueError("final_fraction must be between zero and one")
        if self.stage not in (None, "A", "B", "C"):
            raise ValueError("unknown training stage")
        peak = self.stage_a_peak_gib
        if peak is not None and (
            self.stage != "A"
            or type(peak) not in (int, float)
            or not math.isfinite(peak)
            or peak <= 0
        ):
            raise ValueError("measured peak must be finite and positive for stage A")
        if type(self.shape_window) is not int or not 32 <= self.shape_window <= 64:
            raise ValueError("shape window outside 32..64")
        if type(self.microbatch) is not int or not 8 <= self.microbatch <= 32:
            raise ValueError("microbatch outside 8..32")
        if self.compile_fallback not in (None, "recompiles", "mfu-regression"):
            raise ValueError("fixed buckets require an observed dynamic compilation problem")
        if self.device not in ("cpu", "cuda"):
            raise ValueError("device must be cpu or cuda")
        if self.tracking not in ("disabled", "offline", "online"):
            raise ValueError("unknown tracking mode")
        if type(self.overfit) is not bool or not self.project:
            raise ValueError("invalid overfit or tracking project")

    def rate_for_update(self, update: int) -> float:
        """One-indexed stage-local update; progress and config fully determine LR."""
        if type(update) is not int or not 1 <= update <= self.max_steps:
            raise ValueError("learning-rate update is outside the stage")
        if self.learning_rate_schedule == "warmup-cosine":
            if update <= self.warmup_updates:
                return self.learning_rate * (update / self.warmup_updates)
            progress = (update - self.warmup_updates) / (self.max_steps - self.warmup_updates)
            cosine = 0.5 * (1 + math.cos(math.pi * progress))
            return self.learning_rate * (self.final_fraction + (1 - self.final_fraction) * cosine)
        half = self.max_steps // 2
        if self.learning_rate_schedule == "constant" or update <= half:
            return self.learning_rate
        fraction = (update - half) / (self.max_steps - half)
        return self.learning_rate * (1 - 0.9 * fraction)


@dataclass(frozen=True)
class StepRecord:
    step: int
    tasks: int
    examples: int
    task_ids: tuple[str, ...]
    losses: dict[str, float]
    overall_loss: float
    gradient_norm: float
    parameter_delta: float
    learning_rate: float
    seconds: float


class TaskSource(Protocol):
    """One pending batch; acknowledge only after a successful optimizer update."""

    @property
    def identity(self) -> str: ...
    def next_batch(self) -> tuple[Episode | CompactEpisode, ...]: ...
    def acknowledge(self) -> None: ...
    def state_dict(self) -> dict[str, object]: ...
    def restore(self, state: dict[str, object]) -> None: ...
    def close(self) -> None: ...


@runtime_checkable
class DurableTaskSource(Protocol):
    """Optional rolling-data contract: acknowledge is not durable reclamation."""

    def checkpoint_required(self) -> bool: ...
    def commit_checkpoint(self, state: dict[str, object], checkpoint_path: Path) -> None: ...


def verification_config(
    profile: str,
    *,
    tracking: Literal["disabled", "offline", "online"] = "offline",
    project: str = "r0",
    entity: str | None = None,
) -> TrainingConfig:
    if profile not in ("cpu", "colab", "cpu-v2", "colab-v2"):
        raise ValueError("unknown verification profile")
    colab = profile in ("colab", "colab-v2")
    return TrainingConfig(
        max_steps=3000 if colab else 256,
        max_wall_seconds=1800 if colab else 300,
        max_memory_gib=8 if colab else 2,
        device="cuda" if colab else "cpu",
        learning_rate_schedule="linear-cooldown" if profile.endswith("-v2") else "constant",
        tracking=tracking,
        project=project,
        entity=entity,
    )
