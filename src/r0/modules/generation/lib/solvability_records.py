"""Probe-relative solvability controls and immutable bounded selection receipts."""

import math
from dataclasses import dataclass

from r0.modules.generation.lib.learning_curves import LearningCurveProtocol


@dataclass(frozen=True, slots=True)
class SolvabilitySelectionPlan:
    protocol: LearningCurveProtocol
    model: str
    train_size: int
    cutoffs: tuple[float, float]
    logit_means: tuple[float, float, float]
    logit_scales: tuple[float, float, float]
    draws: int
    version: str = "solvability-gaussian-logits-r0-v1"

    def __post_init__(self) -> None:
        if (
            self.version != "solvability-gaussian-logits-r0-v1"
            or type(self.protocol) is not LearningCurveProtocol
            or self.model not in ("linear", "forest")
            or type(self.train_size) is not int
            or self.train_size not in self.protocol.train_sizes
            or type(self.cutoffs) is not tuple
            or len(self.cutoffs) != 2
            or type(self.logit_means) is not tuple
            or len(self.logit_means) != 3
            or type(self.logit_scales) is not tuple
            or len(self.logit_scales) != 3
            or any(
                type(v) not in (int, float) or not math.isfinite(v)
                for v in (*self.cutoffs, *self.logit_means, *self.logit_scales)
            )
            or not self.cutoffs[0] < self.cutoffs[1] <= 1
            or any(v < 0 for v in self.logit_scales)
            or type(self.draws) is not int
            or not 1 <= self.draws <= 64
        ):
            raise ValueError(
                "solvability selection requires explicit bounded probe and mixture laws"
            )


@dataclass(frozen=True, slots=True)
class SolvabilityFold:
    repeat: int
    fit_rows: tuple[int, ...]
    holdout_rows: tuple[int, ...]
    constant_losses: tuple[float, ...]
    model_losses: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class SolvabilityProbe:
    candidate_id: str
    status: str
    reason: str | None
    report_status: str
    report_reason: str | None
    folds: tuple[SolvabilityFold, ...]
    skill: float | None
    category: str | None
    constant_loss: float | None
    model_loss: float | None
    loss_definition: str | None = None


@dataclass(frozen=True, slots=True)
class SolvabilityDraw:
    draw: int
    category: str
    status: str
    candidate_index: int | None
    candidate_id: str | None


@dataclass(frozen=True, slots=True)
class SolvabilitySelection:
    plan: SolvabilitySelectionPlan
    seed: int
    probes: tuple[SolvabilityProbe, ...]
    logits: tuple[float, ...]
    probabilities: tuple[float, ...]
    draws: tuple[SolvabilityDraw, ...]
    selected_indices: tuple[int, ...]
    status: str
    version: str = "solvability-selection-receipt-r0-v1"
