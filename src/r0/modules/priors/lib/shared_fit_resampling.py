"""Outer fitting-table row coupling, independent of backend forest bootstrap."""

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class SharedFitResampling:
    mode: str = "full"
    rows: int = 128
    seed: int = 0
    version: str = "shared-fit-outer-resampling-r0-v1"

    def __post_init__(self) -> None:
        if (
            self.version != "shared-fit-outer-resampling-r0-v1"
            or self.mode not in ("full", "shared-bootstrap", "independent-bootstrap")
            or type(self.rows) is not int
            or not 1 <= self.rows <= 1024
            or type(self.seed) is not int
            or not 0 <= self.seed < 2**63
        ):
            raise ValueError("invalid shared fitting resampling policy")

    def indices(self, population_rows: int, node: int) -> tuple[int, ...]:
        if (
            type(population_rows) is not int
            or not 1 <= population_rows <= 1024
            or type(node) is not int
            or not 0 <= node < 1024
        ):
            raise ValueError("invalid resampling population or node")
        if self.mode == "full":
            if self.rows != population_rows:
                raise ValueError("full-population fitting must retain every row")
            return tuple(range(population_rows))
        key = node if self.mode == "independent-bootstrap" else 0
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, 0x534652, key]))
        return tuple(map(int, rng.integers(population_rows, size=self.rows)))


@dataclass(frozen=True, slots=True)
class SharedFitResamplingPrior:
    """Joint categorical choices retain dependency between mode and row count."""

    choices: tuple[tuple[str, int], ...] = (("full", 128),)
    probabilities: tuple[float, ...] = (1.0,)
    version: str = "shared-fit-resampling-prior-r0-v1"

    def __post_init__(self) -> None:
        if (
            self.version != "shared-fit-resampling-prior-r0-v1"
            or type(self.choices) is not tuple
            or not 1 <= len(self.choices) <= 128
            or type(self.probabilities) is not tuple
            or len(self.probabilities) != len(self.choices)
            or any(
                type(p) not in (int, float) or not math.isfinite(p) or p < 0
                for p in self.probabilities
            )
            or not math.isclose(sum(self.probabilities), 1, rel_tol=0, abs_tol=1e-12)
        ):
            raise ValueError("invalid joint categorical resampling prior")
        for choice in self.choices:
            if type(choice) is not tuple or len(choice) != 2:
                raise ValueError("resampling choices require mode and row count")
            SharedFitResampling(*choice)

    def sample(self, seed: int) -> SharedFitResampling:
        if type(seed) is not int or not 0 <= seed < 2**63:
            raise ValueError("resampling prior requires a bounded seed")
        rng = np.random.default_rng(np.random.SeedSequence([seed, 0x534653]))
        mode, rows = self.choices[int(rng.choice(len(self.choices), p=self.probabilities))]
        return SharedFitResampling(mode, rows, seed)
