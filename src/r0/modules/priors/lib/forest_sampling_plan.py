"""Explicit RF/ExtraTrees resampling controls, preserving legacy plan identities."""

from dataclasses import asdict, dataclass
from typing import Any, cast

from r0.modules.priors.lib.activation_sampling import finite_number
from r0.modules.priors.lib.fitted_tree_plan import FittedTreePlan


@dataclass(frozen=True, slots=True)
class ForestSamplingPlan(FittedTreePlan):
    family: str = "rf"
    bootstrap: bool = True
    max_samples: int | float | None = None
    max_features: int | float | str | None = 1.0
    version: str = "explicit-forest-resampling-r0-v1"

    def __post_init__(self) -> None:
        values = asdict(self)
        for name in ("bootstrap", "max_samples", "max_features"):
            values.pop(name)
        values["version"] = "independent-fitted-tree-plan-v1"
        FittedTreePlan(**values)
        if self.version != "explicit-forest-resampling-r0-v1":
            raise ValueError("invalid explicit forest sampling version")
        validate_forest_sampling(self)


def validate_forest_sampling(plan: Any) -> None:
    """Validate controls against actual fitting rows, including one-row support."""
    if plan.family not in ("rf", "extra_trees") or type(plan.bootstrap) is not bool:
        raise ValueError("explicit forest sampling requires RF/ExtraTrees and boolean bootstrap")
    if plan.max_samples is not None and (
        not plan.bootstrap or not _size(plan.max_samples, plan.rows)
    ):
        raise ValueError("max_samples requires bootstrap and a valid row count or fraction")
    feature = plan.max_features
    if feature is not None and not (
        type(feature) is str and feature in ("sqrt", "log2") or _size(feature, plan.input_width)
    ):
        raise ValueError("max_features requires a count, fraction, sqrt, log2 or None")


def _size(value: Any, maximum: int) -> bool:
    return (
        type(value) is int
        and 1 <= value <= maximum
        or type(value) is float
        and finite_number(value)
        and 0 < value <= 1
    )


def fitted_plan_from_dict(data: Any) -> FittedTreePlan:
    from r0.modules.priors.lib.fitted_tree_decoding import fitted_object

    cls = (
        ForestSamplingPlan
        if isinstance(data, dict)
        and cast(dict[str, Any], data).get("version") == "explicit-forest-resampling-r0-v1"
        else FittedTreePlan
    )
    return cls(**fitted_object(data, cls))
