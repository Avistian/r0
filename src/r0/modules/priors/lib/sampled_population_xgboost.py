"""Sample depth/count laws and fit actual parents with retained parameter custody."""

from dataclasses import dataclass, replace

import numpy as np

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.observation_envelope_admission import observation_metadata_cost
from r0.modules.priors.lib.raw_draw_capture import raw_transactions
from r0.modules.priors.lib.raw_draw_records import RawDrawLimits
from r0.modules.priors.lib.recursive_population_ancestors import PopulationAncestors
from r0.modules.priors.lib.xgboost_parameter_sampling import (
    SampledXGBoostPlan,
    XGBoostParameterPrior,
    sample_xgboost_plan,
)
from r0.modules.priors.lib.xgboost_population_graph import (
    XGBoostPopulationGraph,
    admit_xgboost_population_graph,
    fit_xgboost_population_graph,
)
from r0.modules.priors.lib.xgboost_population_plan import PopulationXGBoostPlan

SAMPLED_POPULATION_VERSION = "sampled-population-xgboost-graph-v1"
_DEFAULT_RAW_LIMITS = RawDrawLimits()


def admit_sampled_population_xgboost(
    base: PopulationAncestors,
    priors: tuple[tuple[int, XGBoostParameterPrior], ...],
    population: str,
    seed: int,
    task_id: int,
    limits: CausalLimits,
    raw_limits: RawDrawLimits,
) -> tuple[int, int]:
    if (
        type(priors) is not tuple
        or not priors
        or any(
            type(pair) is not tuple
            or len(pair) != 2
            or type(pair[0]) is not int
            or type(pair[1]) is not XGBoostParameterPrior
            or type(pair[1].base) is not PopulationXGBoostPlan
            for pair in priors
        )
    ):
        raise ValueError("sampled population XGBoost requires actual-population node priors")
    if tuple(i for i, _ in priors) != tuple(sorted({i for i, _ in priors})):
        raise ValueError("sampled population XGBoost priors must be ordered unique")
    worst: list[tuple[int, PopulationXGBoostPlan]] = []
    for node, prior in priors:
        prior.admit(limits)
        assert isinstance(prior.base, PopulationXGBoostPlan)
        worst.append((node, replace(prior.base, depth=prior.depth_cap, estimators=prior.count_cap)))
    numbers, storage = observation_metadata_cost(priors, limits)
    # Two scalar draws and two bounded JSON snapshots per node; reserve replay
    # copies as well as retained records alongside the worst-case fitted models.
    reservation = (
        4 * numbers + 256 * len(priors),
        4 * storage + sum(8 * p.raw_limits.state_bytes + 16384 for _, p in priors),
    )
    admit_xgboost_population_graph(
        base,
        tuple(worst),
        population,
        seed,
        task_id,
        limits,
        raw_limits,
        parameter_reservation=reservation,
    )
    return reservation


@dataclass(frozen=True, slots=True)
class SampledXGBoostPopulationGraph(XGBoostPopulationGraph):
    parameter_samples: tuple[tuple[int, SampledXGBoostPlan], ...] = ()
    version: str = SAMPLED_POPULATION_VERSION

    def validate(self) -> None:
        if (
            self.version != SAMPLED_POPULATION_VERSION
            or type(self.parameter_samples) is not tuple
            or not self.parameter_samples
            or any(
                type(pair) is not tuple
                or len(pair) != 2
                or type(pair[0]) is not int
                or type(pair[1]) is not SampledXGBoostPlan
                for pair in self.parameter_samples
            )
            or tuple(n for n, _ in self.parameter_samples) != tuple(f.node for f in self.fits)
        ):
            raise ValueError("sampled population XGBoost requires ordered parameter/fit bindings")
        for (_, sample), fit in zip(self.parameter_samples, self.fits, strict=True):
            if (
                type(sample.plan) is not PopulationXGBoostPlan
                or sample.plan != fit.realization.plan
            ):
                raise ValueError("sampled population XGBoost plan differs from actual fit binding")
        for (_, left), (_, right) in zip(
            self.parameter_samples, self.parameter_samples[1:], strict=False
        ):
            if left.final_rng != right.initial_rng:
                raise ValueError("sampled population XGBoost parameter stream chain differs")
        XGBoostPopulationGraph.validate(self)


def sample_parameterized_xgboost_population_graph(
    base: PopulationAncestors,
    priors: tuple[tuple[int, XGBoostParameterPrior], ...],
    *,
    population: str,
    seed: int,
    task_id: int,
    parameter_rng: np.random.Generator,
    target_rng: np.random.Generator,
    backend_rng: np.random.Generator,
    limits: CausalLimits | None = None,
    raw_limits: RawDrawLimits = _DEFAULT_RAW_LIMITS,
) -> SampledXGBoostPopulationGraph:
    cap = base.limits if limits is None else limits
    admit_sampled_population_xgboost(base, priors, population, seed, task_id, cap, raw_limits)
    with raw_transactions(
        dict(parameters=parameter_rng, targets=target_rng, backend=backend_rng), None
    ) as (streams, _):
        samples = tuple(
            (node, sample_xgboost_plan(prior, rng=streams["parameters"], limits=cap))
            for node, prior in priors
        )
        plans: list[tuple[int, PopulationXGBoostPlan]] = []
        for node, sample in samples:
            assert isinstance(sample.plan, PopulationXGBoostPlan)
            plans.append((node, sample.plan))
        graph = fit_xgboost_population_graph(
            base,
            tuple(plans),
            population=population,
            seed=seed,
            task_id=task_id,
            target_rng=streams["targets"],
            backend_rng=streams["backend"],
            limits=cap,
            raw_limits=raw_limits,
        )
        return SampledXGBoostPopulationGraph(
            graph.base,
            graph.fits,
            graph.population,
            graph.fit_seed,
            graph.fit_task_id,
            graph.limits,
            graph.raw_limits,
            parameter_samples=samples,
        )
