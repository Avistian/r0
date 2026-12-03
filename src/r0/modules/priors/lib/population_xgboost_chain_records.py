"""Whole fitted-source custody around the existing ordered policy receipts."""

from dataclasses import asdict, dataclass, replace
from typing import cast

from r0.modules.priors.lib.intervention_chain_records import (
    MAX_CHAIN_STEPS,
    InterventionChain,
    InterventionChainStep,
)
from r0.modules.priors.lib.representatives import record_fingerprint
from r0.modules.priors.lib.xgboost_population_graph import XGBoostPopulationGraph


@dataclass(frozen=True, slots=True)
class PopulationXGBoostInterventionChain:
    source: XGBoostPopulationGraph
    steps: tuple[InterventionChainStep, ...]
    version: str = "population-xgboost-intervention-chain-r0-v1"

    def __post_init__(self) -> None:
        if (
            not isinstance(cast(object, self.source), XGBoostPopulationGraph)
            or self.version != "population-xgboost-intervention-chain-r0-v1"
            or type(self.steps) is not tuple
            or not 1 <= len(self.steps) <= MAX_CHAIN_STEPS
        ):
            raise ValueError("population XGBoost chain requires whole source and bounded steps")
        parent = record_fingerprint(asdict(self.source))
        for step in self.steps:
            if type(step) is not InterventionChainStep or step.parent_id != parent:
                raise ValueError("population XGBoost chain immediate parent differs")
            parent = record_fingerprint((parent, asdict(step)))
        ordinary_chain(self)

    @property
    def identity(self) -> str:
        parent = record_fingerprint(asdict(self.source))
        for step in self.steps:
            parent = record_fingerprint((parent, asdict(step)))
        return parent

    @property
    def task(self):
        return self.source.task

    @property
    def limits(self):
        return self.source.limits

    def validate_replay(self) -> None:
        from r0.modules.priors.lib.population_xgboost_chain_sampling import (
            population_xgboost_chain_from_dict,
        )

        population_xgboost_chain_from_dict(asdict(self), limits=self.limits)


def ordinary_chain(chain: PopulationXGBoostInterventionChain) -> InterventionChain:
    """Rebind only lineage for existing execution; never discard the outer source."""
    origin = chain.source.runtime
    parent = record_fingerprint(asdict(origin))
    steps: list[InterventionChainStep] = []
    for step in chain.steps:
        inner = replace(step, parent_id=parent)
        steps.append(inner)
        parent = record_fingerprint((parent, asdict(inner)))
    return InterventionChain(origin, tuple(steps))
