"""Retained group-level activation logits for the pinned TabICL factory law."""

import math
from dataclasses import dataclass

import numpy as np
import torch

from r0.modules.priors.lib.raw_draw_capture import raw_transactions


@dataclass(frozen=True, slots=True)
class TabICLActivationChoice:
    """One group-owned logit realization, reused for every layer invocation.

    This record describes the numerical law, not upstream Torch/NumPy bit
    identity. A diverse factory's recursive uniform catalog choices are reduced
    to their equivalent uniform distribution over terminal activation types.
    """

    logits: tuple[float, ...]
    random_functions: bool = True
    diverse: bool = True
    version: str = "tabicl-9530bd6-activation-choice-v1"

    def __post_init__(self) -> None:
        count = (28 if self.random_functions else 18) * (2 if self.diverse else 1)
        if (
            self.version != "tabicl-9530bd6-activation-choice-v1"
            or type(self.random_functions) is not bool
            or type(self.diverse) is not bool
            or type(self.logits) is not tuple
            or len(self.logits) != count
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in self.logits)
            or self.logits[0] != 1.0
            or any(not -5.0 <= v <= 6.0 for v in self.logits[1:])
        ):
            raise ValueError("invalid TabICL activation meta-choice realization")

    def probabilities(self) -> tuple[float, ...]:
        # Upstream computes softmax in float32. Normalize its promoted values for
        # NumPy categorical admission rather than asserting identical RNG draws.
        probabilities = torch.softmax(torch.tensor(self.logits, dtype=torch.float32), 0)
        weights = probabilities.double().numpy()
        return tuple(float(v) for v in weights / weights.sum())


def sample_tabicl_activation_choice(
    rng: np.random.Generator, *, random_functions: bool = True, diverse: bool = True
) -> TabICLActivationChoice:
    """Sample group logits once; caller chooses their group/subgroup lifetime."""
    if type(random_functions) is not bool or type(diverse) is not bool:
        raise ValueError("TabICL activation catalog switches must be booleans")
    count = (28 if random_functions else 18) * (2 if diverse else 1)
    with raw_transactions({"hyperparameters": rng}, None) as (streams, _):
        logits = (
            1.0,
            *(float(v) for v in streams["hyperparameters"].uniform(-5.0, 6.0, count - 1)),
        )
        return TabICLActivationChoice(logits, random_functions, diverse)


def choose_tabicl_layer_types(
    choice: TabICLActivationChoice, count: int, *, rng: np.random.Generator
) -> tuple[str, ...]:
    """Realize independently invoked layer factories under shared retained logits."""
    from r0.modules.priors.lib.tabicl_selector import TABICL_SIMPLE_TYPES

    if (
        type(choice) is not TabICLActivationChoice
        or type(count) is not int
        or not 0 <= count <= 1024
    ):
        raise ValueError("invalid TabICL layer-choice request")
    pool = TABICL_SIMPLE_TYPES + (("fourier",) * 10 if choice.random_functions else ())
    probabilities = choice.probabilities()
    with raw_transactions({"parameters": rng}, None) as (streams, _):
        active = streams["parameters"]
        types: list[str] = []
        for _ in range(count):
            slot = int(active.choice(len(probabilities), p=probabilities))
            if slot >= len(pool):
                slot = int(active.integers(len(pool)))
            types.append(pool[slot])
        return tuple(types)
