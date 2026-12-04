"""TAFFY's discrete environment-count/operator mixture over explicitly declared operators."""

import json
from dataclasses import asdict, dataclass, replace
from typing import Any

import numpy as np

from r0.modules.priors.lib.causal_intervention_decoding import intervention_from_dict
from r0.modules.priors.lib.causal_intervention_records import (
    CausalInterventionRecipe,
    HardIntervention,
    SoftIntervention,
)
from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.environment_assembly import (
    EnvironmentAssemblyRecipe,
    generate_environment_assembly,
)
from r0.modules.priors.lib.environment_weights import EnvironmentWeightPlan
from r0.modules.priors.lib.fitted_tree_decoding import fitted_array, fitted_object
from r0.modules.priors.lib.function_metadata import admit_function_metadata
from r0.modules.priors.lib.functional_causal import FunctionalCausalRecipe
from r0.modules.priors.lib.functional_causal_decoding import functional_recipe_from_dict
from r0.modules.priors.lib.generator_snapshot import snapshot_generator
from r0.modules.priors.lib.joint_function_admission import function_record_cost
from r0.modules.priors.lib.representatives import encode, record_fingerprint
from r0.modules.priors.lib.training_task import TrainingTask


@dataclass(frozen=True, slots=True)
class EnvironmentMixtureRecipe:
    base: FunctionalCausalRecipe
    operators: tuple[EnvironmentWeightPlan | CausalInterventionRecipe, ...]
    version: str = "environment-count-mixture-r0-v1"

    def __post_init__(self) -> None:
        if (
            self.version != "environment-count-mixture-r0-v1"
            or type(self.base) is not FunctionalCausalRecipe
            or type(self.operators) is not tuple
            or len(self.operators) != 5
        ):
            raise ValueError("environment mixture requires five explicitly ordered operators")
        for index, operator in enumerate(self.operators):
            if index < 3:
                if (
                    type(operator) is not EnvironmentWeightPlan
                    or operator.method != ("label", "covariate", "conditional")[index]
                ):
                    raise ValueError("weight operators require label/covariate/conditional order")
            elif (
                type(operator) is not CausalInterventionRecipe
                or not operator.interventions
                or any(
                    type(i) is not (HardIntervention if index == 3 else SoftIntervention)
                    for i in operator.interventions
                )
            ):
                raise ValueError(
                    "environment mixture requires explicit hard then soft interventions"
                )
            # Reserve three repeats of each operator before drawing a mixture.
            assembly = EnvironmentAssemblyRecipe(self.base, (operator, operator, operator))
            count, storage = function_record_cost((self, assembly), self.base.limits)
            rows, width = self.task.rows, self.task.features + len(self.base.target) + 8
            retained = 64 * rows
            working = 4 * self.base.admit()["estimated_working_bytes"] + 512 * rows * width
            if isinstance(operator, EnvironmentWeightPlan):
                retained += (
                    48 * operator.pool_rows
                    + 12
                    * min(operator.pool_rows, max(self.task.classes, operator.regression_bins))
                    * self.task.features
                )
                working += (
                    3
                    * self.base.admit(evaluation_rows=operator.pool_rows)["estimated_working_bytes"]
                    + 384 * operator.pool_rows * width
                )
            else:
                working += 3 * operator.admit()["estimated_working_bytes"]
            if (
                count + retained > self.base.limits.parameters
                or working + 4 * storage > self.base.limits.working_bytes
            ):
                raise ValueError("environment mixture aggregate budget exceeded before selection")

    @property
    def task(self):
        return self.base.task


def environment_mixture_from_dict(
    data: object, *, limits: CausalLimits
) -> EnvironmentMixtureRecipe:
    admit_function_metadata(data, limits)
    fields = fitted_object(data, EnvironmentMixtureRecipe)
    fields["base"] = functional_recipe_from_dict(fields["base"], limits=limits)
    raw = fitted_array(fields["operators"], 5)
    fields["operators"] = tuple(
        EnvironmentWeightPlan(**fitted_object(item, EnvironmentWeightPlan))
        if i < 3
        else intervention_from_dict(item, limits=limits)
        for i, item in enumerate(raw)
    )
    return EnvironmentMixtureRecipe(**fields)


def realize_environment_mixture(
    recipe: EnvironmentMixtureRecipe, *, seed: int, task_id: int
) -> tuple[EnvironmentAssemblyRecipe, dict[str, Any]]:
    recipe.__post_init__()
    if any(type(v) is not int or not 0 <= v < 2**63 for v in (seed, task_id)):
        raise ValueError("environment mixture requires bounded task coordinates")
    rng = np.random.default_rng(np.random.SeedSequence([seed, task_id, 0x54414646, 1]))
    initial = snapshot_generator(rng)
    uniform = float(rng.random())
    count = 1 if uniform < 0.5 else int(rng.integers(2, 5))
    choices = () if count == 1 else tuple(int(i) for i in rng.integers(5, size=count - 1))
    assembly = EnvironmentAssemblyRecipe(recipe.base, tuple(recipe.operators[i] for i in choices))
    return assembly, {
        "environment_count": count,
        "operator_indices": choices,
        "single_uniform": uniform,
        "single_probability": 0.5,
        "multi_counts": [2, 3, 4],
        "operator_probabilities": [0.2] * 5,
        "operator_names": ["label", "covariate", "conditional", "hard", "soft"],
        "initial": asdict(initial),
        "final": asdict(snapshot_generator(rng)),
    }


def generate_environment_mixture(
    recipe: EnvironmentMixtureRecipe, *, seed: int, task_id: int, device: str = "cpu"
) -> TrainingTask:
    if device != "cpu":
        raise ValueError("environment mixture requires CPU")
    assembly, receipt = realize_environment_mixture(recipe, seed=seed, task_id=task_id)
    task = generate_environment_assembly(assembly, seed=seed, task_id=task_id)
    config = asdict(recipe)
    record = json.loads(task.recipe_json)
    record["recipe"] = config
    record["execution"]["implementation"] = recipe.version
    source = record_fingerprint((config, seed, task_id))
    receipt.update(
        version=recipe.version,
        family="environment_count_mixture",
        assembly=json.loads(task.mechanism_json),
    )
    admit_function_metadata((config, receipt), recipe.base.limits)
    return replace(
        task,
        source_task_id=source,
        episode_id=record_fingerprint((source, recipe.task.context_rows, recipe.task.split)),
        recipe_json=encode(record),
        mechanism_json=encode(receipt),
    )
