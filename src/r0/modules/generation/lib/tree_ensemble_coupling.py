"""Explicit mixture of shared and independent construction streams."""

import math
from dataclasses import dataclass
from typing import Any, cast

import numpy as np


@dataclass(frozen=True, slots=True)
class TreeEnsembleCoupling:
    probability: float = 0.5
    version: str = "r0-common-stream-v1"

    def __post_init__(self) -> None:
        if (
            self.version not in ("r0-common-stream-v1", "r0-structure-stream-v2")
            or type(self.probability) not in (int, float)
            or not math.isfinite(self.probability)
            or not 0 <= self.probability <= 1
        ):
            raise ValueError("common-stream coupling requires a probability in [0,1]")


def coupling_from_dict(value: Any) -> TreeEnsembleCoupling:
    if type(value) is not dict:
        raise ValueError("ensemble coupling fields differ")
    data = cast(dict[str, Any], value)
    if set(data) != {"probability", "version"}:
        raise ValueError("ensemble coupling fields differ")
    return TreeEnsembleCoupling(data["probability"], data["version"])


def coupling_members(
    coupling: TreeEnsembleCoupling, count: int, *, construction_seed: int, seed: int, task_id: int
) -> list[bool]:
    rng = np.random.default_rng(
        np.random.SeedSequence([0x434F5550, construction_seed, seed, task_id])
    )
    return [bool(value < coupling.probability) for value in rng.random(count)]
