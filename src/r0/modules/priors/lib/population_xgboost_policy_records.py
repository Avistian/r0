"""A typed policy retains its full actual-parent XGBoost construction source."""

from dataclasses import asdict, dataclass
from typing import cast

from r0.modules.priors.lib.typed_policy_records import SampledTypedInterventionPolicy
from r0.modules.priors.lib.xgboost_population_graph import XGBoostPopulationGraph


@dataclass(frozen=True, slots=True)
class SampledPopulationXGBoostPolicy:
    source: XGBoostPopulationGraph
    policy: SampledTypedInterventionPolicy
    version: str = "sampled-population-xgboost-policy-r0-v1"

    def __post_init__(self) -> None:
        if (
            not isinstance(cast(object, self.source), XGBoostPopulationGraph)
            or type(self.policy) is not SampledTypedInterventionPolicy
            or self.version != "sampled-population-xgboost-policy-r0-v1"
        ):
            raise ValueError("invalid whole-source population XGBoost policy")

    @property
    def task(self):
        return self.source.task

    @property
    def limits(self):
        return self.policy.request.limits

    def validate_replay(self) -> None:
        from r0.modules.priors.lib.population_xgboost_policy_sampling import (
            population_xgboost_policy_from_dict,
        )

        population_xgboost_policy_from_dict(asdict(self), limits=self.limits)
