"""Architecture dimensions, task-specific projections and prediction heads."""

from dataclasses import dataclass
from typing import Literal

import torch
from torch import nn
from torch.nn import functional as F

from .layers import Linear, parameter


@dataclass(frozen=True)
class TabICLv2Config:
    """The reference or one controlled change to its attention layout."""

    task: Literal["classification", "regression", "shared"] = "shared"
    profile: Literal["paper", "medium", "small", "cpu"] = "paper"

    encoding: Literal[
        "rank", "support", "pairs", "symmetric", "equivariant", "equivariant-pairs", "relative"
    ] = "rank"
    v2_layout: bool = False
    trunk: Literal["tabicl", "axial", "latent-row", "induced-icl"] = "tabicl"

    def __post_init__(self) -> None:
        if self.trunk not in ("tabicl", "axial", "latent-row", "induced-icl") or (
            self.trunk != "tabicl" and not self.v2_layout
        ):
            raise ValueError("the experimental trunks require the v2 layout")
        if type(self.v2_layout) is not bool or (self.v2_layout and self.encoding != "rank"):
            raise ValueError("the released layout requires the original feature path")
        if self.encoding not in (
            "rank",
            "support",
            "pairs",
            "symmetric",
            "equivariant",
            "equivariant-pairs",
            "relative",
        ):
            raise ValueError("unknown feature encoding")
        if self.task not in ("classification", "regression", "shared") or self.profile not in (
            "paper",
            "medium",
            "small",
            "cpu",
        ):
            raise ValueError("unknown TabICLv2 task or profile")

    @property
    def context_slots(self) -> int:
        return 8 if self.profile == "cpu" else 512

    @property
    def dimensions(self) -> tuple[int, int, int, int, int, int]:
        # Cell width, heads, inducing states, column layers, row layers, ICL layers.
        return {
            "cpu": (16, 2, 8, 1, 1, 2),
            "small": (48, 4, 32, 2, 2, 4),
            "medium": (80, 8, 64, 2, 2, 8),
            "paper": (128, 8, 128, 3, 3, 12),
        }[self.profile]


class LabelProjection(Linear):
    """A lookup with an additional shared bias, including for the ICL target embedding."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.embedding(x, self.weight.T) + self.bias


class TaskLayers(nn.Module):
    def __init__(
        self, d: int, regression: bool, rng: torch.Generator, *, v2_layout: bool = False
    ) -> None:
        super().__init__()
        inputs, outputs = (1, 999) if regression else (10, 10)
        if regression:
            self.early: nn.Module = Linear(inputs, d, rng)
            self.late: nn.Module = Linear(inputs, 4 * d, rng)
        elif v2_layout:
            self.early = LabelProjection(inputs, d, rng)
            self.late = LabelProjection(inputs, 4 * d, rng)
        else:
            self.early = nn.Embedding(inputs, d, _weight=parameter((inputs, d), rng, 0.2))
            self.late = nn.Embedding(inputs, 4 * d, _weight=parameter((inputs, 4 * d), rng, 0.2))
        self.head = nn.Sequential(Linear(4 * d, 8 * d, rng), nn.GELU(), Linear(8 * d, outputs, rng))
