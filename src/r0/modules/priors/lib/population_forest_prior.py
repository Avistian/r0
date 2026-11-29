"""Sampled forest controls bound to actual support, batch or independent rows."""

from dataclasses import asdict, dataclass

from r0.modules.priors.lib.fitted_population_plan import PopulationTreePlan
from r0.modules.priors.lib.fitted_tree_plan import FittedTreePlan
from r0.modules.priors.lib.forest_sampling_prior import (
    FOREST_PARAMETERS,
    forest_parameter_options,
    validate_forest_parameter_prior,
)
from r0.modules.priors.lib.population_forest_sampling import PopulationForestSamplingPlan
from r0.modules.priors.lib.population_parameter_prior import PopulationTreeParameterPrior


@dataclass(frozen=True, slots=True)
class PopulationForestSamplingParameterPrior(PopulationTreeParameterPrior):
    base: PopulationForestSamplingPlan = PopulationForestSamplingPlan()
    version: str = "population-forest-parameter-prior-r0-v1"

    def __post_init__(self) -> None:
        validate_forest_parameter_prior(
            self, PopulationForestSamplingPlan, "population-forest-parameter-prior-r0-v1"
        )
        self.options()

    def options(self) -> tuple[FittedTreePlan, ...]:
        fields = asdict(self.base)
        for name in FOREST_PARAMETERS:
            fields.pop(name)
        fields["version"] = "population-fitted-tree-plan-v1"
        ordinary = PopulationTreeParameterPrior(
            base=PopulationTreePlan(**fields),
            laws=tuple(pair for pair in self.laws if pair[0] not in FOREST_PARAMETERS),
            population=self.population,
            raw_limits=self.raw_limits,
        ).options()
        return forest_parameter_options(self, ordinary)
