"""Bounded architecture, masks and differentiable prediction contracts."""

from dataclasses import dataclass

import torch

from r0.modules.episodes import CompactPredictorView, PredictorView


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
    execution_profile: str = "reference"
    attention_chunk_tokens: int = 262_144

    def __post_init__(self) -> None:
        if self.execution_profile not in ("reference", "a100-v1", "a100-context-v2"):
            raise ValueError("unknown learner execution profile")
        scaled = self.scaled
        for name, value in vars(self).items():
            if name == "execution_profile":
                continue
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.max_classes < 3 or self.max_classes > (100 if scaled else 32):
            raise ValueError(f"max_classes must be between 3 and {100 if scaled else 32}")
        if self.cell_width % self.cell_heads or (4 * self.cell_width) % self.icl_heads:
            raise ValueError("attention width must be divisible by head count")
        limits = dict(
            max_context=60_000 if scaled else 4096,
            max_queries=60_000 if scaled else 1024,
            max_features=512 if scaled else 128,
            category_capacity=256,
            cell_width=128,
            inducing_states=128 if scaled else 64,
            cell_heads=16,
            icl_heads=16,
            column_blocks=8,
            row_blocks=8,
            icl_blocks=32 if scaled else 8,
            attention_chunk_tokens=4_194_304,
        )
        for name, limit in limits.items():
            if getattr(self, name) > limit:
                raise ValueError(f"{name} exceeds declared allocation ceiling {limit}")

    @property
    def scaled(self) -> bool:
        return self.execution_profile != "reference"

    @property
    def context_readout(self) -> bool:
        return self.execution_profile == "a100-context-v2"

    @classmethod
    def a100(cls, *, scale: str = "pilot", max_features: int = 256) -> "LearnerConfig":
        """Default to 256 features. Wider profiles up to 512 require GPU qualification."""
        profiles = {
            "pilot": (32, 16, 2, 2),
            "small": (64, 128, 3, 12),
            "medium": (128, 128, 3, 12),
            "target": (128, 128, 3, 24),
        }
        if scale not in profiles:
            raise ValueError("unknown A100 model scale")
        width, inducing, blocks, icl = profiles[scale]
        return cls(
            execution_profile="a100-v1",
            max_context=48_000,
            max_queries=12_000,
            max_features=max_features,
            max_classes=100,
            cell_width=width,
            inducing_states=inducing,
            cell_heads=4,
            column_blocks=blocks,
            row_blocks=blocks,
            icl_blocks=icl,
        )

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
    view: PredictorView | CompactPredictorView
    prediction: Prediction
    tensors: dict[str, torch.Tensor]
    preprocessing: dict[str, object]
