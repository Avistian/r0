"""Standalone probability-leaf forest request; source trees provide routing only."""

from dataclasses import dataclass, replace
from typing import Any

from r0.modules.priors.lib.activation_sampling import finite_number
from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.direct_forest_decoding import direct_forest_from_dict
from r0.modules.priors.lib.direct_forest_recipe import DirectForestRecipe
from r0.modules.priors.lib.linear import LinearRecipe
from r0.modules.priors.lib.probability_forest import (
    CorrelatedProbabilityLeafPrior,
    ProbabilityLeafPrior,
)
from r0.modules.priors.lib.recursive_forest_plan import RecursiveForestPlan


@dataclass(frozen=True, slots=True)
class ProbabilityForestRecipe:
    structure: DirectForestRecipe = DirectForestRecipe(
        plan=RecursiveForestPlan(leaf_scale=(0.0,), source="r0-extension-v1")
    )
    leaves: ProbabilityLeafPrior = ProbabilityLeafPrior()
    weights: tuple[float, ...] = ()
    reduction: str = "probability-mean"
    emission: str = "sample"
    version: str = "probability-forest-request-r0-v1"

    def __post_init__(self) -> None:
        if (
            self.version != "probability-forest-request-r0-v1"
            or type(self.structure) is not DirectForestRecipe
            or type(self.leaves) not in (ProbabilityLeafPrior, CorrelatedProbabilityLeafPrior)
            or self.structure.plan.task != "regression"
            or self.structure.plan.leaf_mean != (0.0,)
            or self.structure.plan.leaf_scale != (0.0,)
            or type(self.weights) is not tuple
            or self.weights
            and (
                len(self.weights) != self.structure.plan.estimators
                or any(not finite_number(w) or w < 0 for w in self.weights)
                or not any(self.weights)
            )
            or self.reduction not in ("probability-mean", "log-probability-mean", "hard-vote")
            or self.emission not in ("sample", "argmax")
        ):
            raise ValueError("invalid probability forest recipe or routing-only structure")
        self.admit()

    @property
    def task(self) -> LinearRecipe:
        return replace(
            self.structure.task,
            task_type="binary" if self.leaves.classes == 2 else "multiclass",
            classes=self.leaves.classes,
        )

    def admit(self, limits: CausalLimits | None = None) -> dict[str, int]:
        from r0.modules.priors.lib.recursive_forest_plan import recursive_effective_limits

        limits = (
            self.structure.limits
            if limits is None
            else recursive_effective_limits(self.structure.limits, limits)
        )
        base = self.structure.admit(limits)
        leaf_numbers = self.structure.plan.worst_nodes * self.leaves.classes
        # At most one shared class vector per leaf, independent of grouping.
        factor = 2 if isinstance(self.leaves, CorrelatedProbabilityLeafPrior) else 1
        leaf_numbers *= factor
        parameters = base["parameters"] + leaf_numbers
        working = (
            base["estimated_working_bytes"]
            + leaf_numbers * 512
            + self.structure.rows * self.structure.plan.estimators * self.leaves.classes * 32
        )
        if parameters > limits.parameters or working > limits.working_bytes:
            raise ValueError("probability forest aggregate limits exceeded")
        if self.leaves.family != "fixed" and (
            factor * self.structure.plan.worst_nodes > self.structure.raw_limits.draws
            or leaf_numbers > self.structure.raw_limits.numbers
        ):
            raise ValueError("probability leaf raw limits exceeded")
        return {"parameters": parameters, "estimated_working_bytes": working}


def probability_forest_from_dict(
    data: dict[str, Any], *, limits: CausalLimits
) -> ProbabilityForestRecipe:
    fields = dict(data)
    try:
        structure = direct_forest_from_dict(fields["structure"], limits=limits)
        if not isinstance(structure, DirectForestRecipe):
            raise ValueError("probability forest requires a routing request")
        fields["structure"] = structure
        leaf_fields = dict(fields["leaves"])
        leaf_fields["parameters"] = tuple(leaf_fields["parameters"])
        prior_type = (
            CorrelatedProbabilityLeafPrior
            if leaf_fields.get("version") == "correlated-probability-leaf-r0-v2"
            else ProbabilityLeafPrior
        )
        fields["leaves"] = prior_type(**leaf_fields)
        if "weights" in fields:
            fields["weights"] = tuple(fields["weights"])
        result = ProbabilityForestRecipe(**fields)
        result.admit(limits)
        return result
    except (TypeError, KeyError) as error:
        raise ValueError("invalid probability forest fields") from error
