"""Jointly admitted per-task forest resampling laws using existing scalar draws."""

from dataclasses import asdict, dataclass, replace
from typing import Any

from r0.modules.priors.lib.fitted_parameter_laws import FittedParameterLaw
from r0.modules.priors.lib.fitted_parameter_prior import PARAMETERS, FittedTreeParameterPrior
from r0.modules.priors.lib.fitted_tree_plan import FittedTreePlan
from r0.modules.priors.lib.forest_sampling_plan import ForestSamplingPlan
from r0.modules.priors.lib.raw_draw_records import RawDrawLimits

FOREST_PARAMETERS = ("bootstrap", "max_samples", "max_features")


def forest_parameter_value(name: str, value: Any, kind: str = "fixed") -> Any:
    if name in ("max_samples", "max_features") and kind in ("uniform", "log-uniform"):
        return float(value)
    if name == "bootstrap":
        if value not in ("on", "off"):
            raise ValueError("bootstrap law requires on/off names")
        return value == "on"
    return None if name in ("max_samples", "max_features") and value == "all" else value


@dataclass(frozen=True, slots=True)
class ForestSamplingParameterPrior(FittedTreeParameterPrior):
    base: ForestSamplingPlan = ForestSamplingPlan()
    version: str = "forest-sampling-parameter-prior-r0-v1"

    def __post_init__(self) -> None:
        validate_forest_parameter_prior(
            self, ForestSamplingPlan, "forest-sampling-parameter-prior-r0-v1"
        )
        self.options()

    def options(self) -> tuple[FittedTreePlan, ...]:
        base_fields = asdict(self.base)
        for name in FOREST_PARAMETERS:
            base_fields.pop(name)
        base_fields["version"] = "independent-fitted-tree-plan-v1"
        ordinary = FittedTreeParameterPrior(
            FittedTreePlan(**base_fields),
            tuple(pair for pair in self.laws if pair[0] not in FOREST_PARAMETERS),
            raw_limits=self.raw_limits,
        ).options()
        return forest_parameter_options(self, ordinary)


def validate_forest_parameter_prior(
    prior: FittedTreeParameterPrior, base_type: type[FittedTreePlan], version: str
) -> None:
    if (
        prior.version != version
        or prior.profile != "r0-explicit-parameter-laws-v1"
        or type(prior.base) is not base_type
        or type(prior.raw_limits) is not RawDrawLimits
        or type(prior.laws) is not tuple
        or len(prior.laws) > 11
        or any(
            type(pair) is not tuple
            or len(pair) != 2
            or pair[0] not in (*PARAMETERS, *FOREST_PARAMETERS)
            or type(pair[1]) is not FittedParameterLaw
            for pair in prior.laws
        )
        or len({pair[0] for pair in prior.laws}) != len(prior.laws)
    ):
        raise ValueError("invalid forest sampling parameter prior")


def forest_parameter_options(
    prior: FittedTreeParameterPrior, ordinary: tuple[FittedTreePlan, ...]
) -> tuple[FittedTreePlan, ...]:
    """Validate resampling against every effective full-population envelope."""
    laws = dict(prior.laws)
    choices: dict[str, tuple[Any, ...]] = {}
    for name in FOREST_PARAMETERS:
        if name not in laws:
            choices[name] = (getattr(prior.base, name),)
            continue
        law = laws[name]
        if name == "bootstrap" and law.kind not in ("fixed", "categorical"):
            raise ValueError("bootstrap requires a fixed or categorical on/off law")
        if (
            name != "bootstrap"
            and law.kind in ("uniform", "log-uniform")
            and not 0 < law.low <= law.high <= 1
        ):
            raise ValueError("continuous forest size laws require fractions in (0,1]")
        choices[name] = tuple(
            forest_parameter_value(name, value, law.kind) for value in law.extrema
        )
    if False in choices["bootstrap"] and any(value is not None for value in choices["max_samples"]):
        raise ValueError(
            "bootstrap-off is incompatible with non-all max_samples; use separate regimes"
        )
    result: list[FittedTreePlan] = []
    for plan in ordinary:
        fields = asdict(plan)
        fields["version"] = prior.base.version
        candidate = type(prior.base)(
            **fields, **{name: choices[name][0] for name in FOREST_PARAMETERS}
        )
        # Validate every categorical option and numeric extreme against every
        # admitted base envelope, including the smallest fitting row count.
        # Resampling never increases the full-table resource envelope.
        for name in ("max_samples", "max_features"):
            for value in choices[name]:
                replace(candidate, **{name: value})
        result.append(candidate)
    return tuple(result)
