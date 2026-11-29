"""Content-bound shared synthetic fit tables, separate from episode populations."""

from dataclasses import asdict, dataclass

import numpy as np

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.fitted_population_draws import population_draws
from r0.modules.priors.lib.fitted_population_fit import admit_population_fit
from r0.modules.priors.lib.fitted_population_plan import MixedFitPopulation, PopulationTreePlan
from r0.modules.priors.lib.joint_point_realization import frozen_matrix
from r0.modules.priors.lib.raw_draw_capture import RawDrawLedger
from r0.modules.priors.lib.raw_draw_records import RawDrawRecord
from r0.modules.priors.lib.representatives import record_fingerprint
from r0.modules.priors.lib.weight_geometry import Matrix, matrix_shape

_DEFAULT_LIMITS = CausalLimits()


def _population(plan: PopulationTreePlan, mixed: MixedFitPopulation, seed: int):
    streams = {
        name: np.random.default_rng(np.random.SeedSequence([seed, 0x534650, index]))
        for index, name in enumerate(("input", "target", "backend"))
    }
    ledger = RawDrawLedger()
    with ledger.transactions(streams) as (staged, capture):
        x, y, _, cardinalities = population_draws(plan, mixed, None, staged, capture)
    return frozen_matrix(x), frozen_matrix(y), cardinalities, ledger.freeze()


@dataclass(frozen=True, slots=True)
class SharedFitPopulation:
    """Sampled tables prove their draws; authored tables bind content, not history.

    Schema uses zero for continuous columns and positive category cardinalities.
    parent_identity binds the ordered parent equations and channel declarations.
    """

    plan: PopulationTreePlan
    inputs: Matrix
    targets: Matrix
    cardinalities: tuple[int, ...]
    parent_identity: str
    provenance: str
    seed: int | None = None
    mixed: MixedFitPopulation | None = None
    raw_draws: tuple[RawDrawRecord, ...] = ()
    version: str = "shared-synthetic-fit-population-r0-v1"

    def __post_init__(self) -> None:
        if (
            type(self.plan) is not PopulationTreePlan
            or self.version != "shared-synthetic-fit-population-r0-v1"
            or type(self.parent_identity) is not str
            or len(self.parent_identity) != 64
            or any(c not in "0123456789abcdef" for c in self.parent_identity)
            or type(self.provenance) is not str
            or not 1 <= len(self.provenance) <= 1024
            or matrix_shape(self.inputs) != (self.plan.rows, self.plan.input_width)
            or matrix_shape(self.targets) != (self.plan.rows, self.plan.output_width)
            or type(self.cardinalities) is not tuple
            or len(self.cardinalities) != self.plan.input_width
            or any(type(c) is not int or not 0 <= c <= 100 for c in self.cardinalities)
            or type(self.raw_draws) is not tuple
            or any(type(draw) is not RawDrawRecord for draw in self.raw_draws)
        ):
            raise ValueError("shared fit population geometry, schema or provenance differs")
        for column, cardinality in enumerate(self.cardinalities):
            if cardinality and any(
                not float(row[column]).is_integer() or not 0 <= row[column] < cardinality
                for row in self.inputs
            ):
                raise ValueError("shared categorical inputs differ from declared schema")
        if self.plan.task == "classification" and any(
            not float(value).is_integer() or not 0 <= value < self.plan.classes
            for row in self.targets
            for value in row
        ):
            raise ValueError("shared target values differ from classification contract")
        if self.seed is None:
            if self.mixed is not None or self.raw_draws:
                raise ValueError("authored populations cannot claim sampled raw custody")
        else:
            if (
                type(self.seed) is not int
                or not 0 <= self.seed < 2**63
                or type(self.mixed) is not MixedFitPopulation
            ):
                raise ValueError("sampled populations require their explicit seed and laws")
            if _population(self.plan, self.mixed, self.seed) != (
                self.inputs,
                self.targets,
                self.cardinalities,
                self.raw_draws,
            ):
                raise ValueError("shared population differs from sampled raw custody")

    @property
    def identity(self) -> str:
        return record_fingerprint(asdict(self))


def sample_shared_fit_population(
    plan: PopulationTreePlan,
    mixed: MixedFitPopulation,
    *,
    seed: int,
    parent_identity: str,
    provenance: str,
    limits: CausalLimits = _DEFAULT_LIMITS,
) -> SharedFitPopulation:
    if (
        type(plan) is not PopulationTreePlan
        or type(mixed) is not MixedFitPopulation
        or type(seed) is not int
        or not 0 <= seed < 2**63
    ):
        raise ValueError("shared sampling requires bounded plan, laws and seed")
    admit_population_fit(plan, limits)
    x, y, cardinalities, draws = _population(plan, mixed, seed)
    return SharedFitPopulation(
        plan, x, y, cardinalities, parent_identity, provenance, seed, mixed, draws
    )
