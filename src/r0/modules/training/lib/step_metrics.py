"""Pending step metadata and detached scalars for a single device-to-host read."""

from dataclasses import dataclass

import torch

from r0.modules.training.lib.contracts import StepRecord


@dataclass
class PendingStep:
    step: int
    tasks: int
    examples: int
    ids: tuple[str, ...]
    kinds: tuple[str, ...]
    rate: float
    seconds: float
    scalars: torch.Tensor

    def record(self, values: list[float]) -> StepRecord:
        total, norm, delta, *losses = values
        by_kind: dict[str, list[float]] = {}
        for kind, value in zip(self.kinds, losses, strict=True):
            by_kind.setdefault(kind, []).append(value)
        return StepRecord(
            self.step,
            self.tasks,
            self.examples,
            self.ids,
            {k: sum(v) / len(v) for k, v in by_kind.items()},
            total,
            norm,
            delta,
            self.rate,
            self.seconds,
        )
