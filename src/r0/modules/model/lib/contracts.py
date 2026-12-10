"""Bounded architecture, masks and differentiable prediction contracts."""

from dataclasses import dataclass

import torch

from r0.modules.episodes import PredictorView


@dataclass(frozen=True)
class LearnerConfig:
    max_context: int = 8
    max_queries: int = 4
    max_features: int = 4
    max_classes: int = 32
    category_capacity: int = 32
    cell_width: int = 16
    inducing_states: int = 4
    cell_heads: int = 2
    icl_heads: int = 4
    column_blocks: int = 1
    row_blocks: int = 1
    icl_blocks: int = 1

    def __post_init__(self) -> None:
        for name, value in vars(self).items():
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.max_classes < 3 or self.max_classes > 32:
            raise ValueError("max_classes must be between 3 and 32")
        if self.cell_width % self.cell_heads or (4 * self.cell_width) % self.icl_heads:
            raise ValueError("attention width must be divisible by head count")
        limits = dict(
            max_context=4096,
            max_queries=1024,
            max_features=128,
            category_capacity=256,
            cell_width=128,
            inducing_states=64,
            cell_heads=16,
            icl_heads=16,
            column_blocks=8,
            row_blocks=8,
            icl_blocks=8,
        )
        for name, limit in limits.items():
            if getattr(self, name) > limit:
                raise ValueError(f"{name} exceeds declared allocation ceiling {limit}")

    @classmethod
    def colab(cls) -> "LearnerConfig":
        return cls(
            max_context=128,
            max_queries=32,
            max_features=32,
            cell_width=32,
            inducing_states=16,
            cell_heads=4,
            column_blocks=2,
            row_blocks=2,
            icl_blocks=2,
        )


@dataclass(frozen=True)
class InputMask:
    """True entries are retained, False entries are structural padding/exclusions."""

    context: tuple[bool, ...] | None = None
    queries: tuple[bool, ...] | None = None
    features: tuple[bool, ...] | None = None


@dataclass(frozen=True)
class Prediction:
    query_ids: tuple[str, ...]
    classes: tuple[str, ...]
    values: torch.Tensor
    # Classification: unmasked full-capacity logits. Regression: standardized raw quantiles.
    raw: torch.Tensor
    quantiles: torch.Tensor | None = None
    levels: tuple[float, ...] = ()
    target_location: float = 0.0
    target_scale: float = 1.0


@dataclass(frozen=True)
class Inspection:
    view: PredictorView
    prediction: Prediction
    tensors: dict[str, torch.Tensor]
    preprocessing: dict[str, object]
