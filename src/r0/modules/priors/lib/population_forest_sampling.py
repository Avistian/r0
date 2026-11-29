"""Explicit resampling for actual support, batch and mixed fitting populations."""

from dataclasses import asdict, dataclass
from typing import Any, cast

from r0.modules.priors.lib.fitted_population_plan import PopulationTreePlan
from r0.modules.priors.lib.forest_sampling_plan import validate_forest_sampling


@dataclass(frozen=True, slots=True)
class PopulationForestSamplingPlan(PopulationTreePlan):
    family: str = "rf"
    bootstrap: bool = True
    max_samples: int | float | None = None
    max_features: int | float | str | None = 1.0
    version: str = "population-forest-resampling-r0-v1"

    def __post_init__(self) -> None:
        values = asdict(self)
        for name in ("bootstrap", "max_samples", "max_features"):
            values.pop(name)
        values["version"] = "population-fitted-tree-plan-v1"
        PopulationTreePlan(**values)
        if self.version != "population-forest-resampling-r0-v1":
            raise ValueError("invalid population forest sampling version")
        validate_forest_sampling(self)


def population_plan_from_dict(data: Any) -> PopulationTreePlan:
    from r0.modules.priors.lib.fitted_tree_decoding import fitted_object

    cls = (
        PopulationForestSamplingPlan
        if isinstance(data, dict)
        and cast(dict[str, Any], data).get("version") == "population-forest-resampling-r0-v1"
        else PopulationTreePlan
    )
    return cls(**fitted_object(data, cls))
