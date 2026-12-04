"""Frozen finite environment composition with independently balanced context/query budgets."""

import json
from dataclasses import asdict, dataclass, replace
from typing import Any, cast

import torch

from r0.modules.priors.lib.causal_intervention_decoding import intervention_from_dict
from r0.modules.priors.lib.causal_intervention_generation import generate_intervened
from r0.modules.priors.lib.causal_intervention_records import (
    CausalInterventionRecipe,
    HardIntervention,
    SoftIntervention,
)
from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.environment_weights import EnvironmentWeightPlan
from r0.modules.priors.lib.fitted_tree_decoding import fitted_array, fitted_object
from r0.modules.priors.lib.function_metadata import admit_function_metadata
from r0.modules.priors.lib.functional_causal import FunctionalCausalRecipe
from r0.modules.priors.lib.functional_causal_decoding import functional_recipe_from_dict
from r0.modules.priors.lib.functional_causal_evaluation import generate_functional_causal
from r0.modules.priors.lib.joint_function_admission import function_record_cost
from r0.modules.priors.lib.linear import LinearRecipe
from r0.modules.priors.lib.representatives import encode, record_fingerprint
from r0.modules.priors.lib.reweighted_environment import (
    ReweightedEnvironmentRecipe,
    generate_reweighted_environment,
)
from r0.modules.priors.lib.training_task import TrainingTask


@dataclass(frozen=True, slots=True)
class EnvironmentAssemblyRecipe:
    base: FunctionalCausalRecipe
    environments: tuple[EnvironmentWeightPlan | CausalInterventionRecipe, ...] = ()
    allocation: str = "balanced-splits-lowest-id-remainder"
    version: str = "environment-assembly-r0-v1"

    def __post_init__(self) -> None:
        if (
            self.version != "environment-assembly-r0-v1"
            or self.allocation != "balanced-splits-lowest-id-remainder"
            or type(self.base) is not FunctionalCausalRecipe
            or type(self.environments) is not tuple
            or len(self.environments) > 3
            or any(
                type(e) not in (EnvironmentWeightPlan, CausalInterventionRecipe)
                for e in self.environments
            )
            or self.base.task.rows > 4096
            or self.base.task.features > 64
        ):
            raise ValueError("environment assembly requires explicit bounded frozen members")
        count = len(self.environments) + 1
        if min(self.task.context_rows, self.task.rows - self.task.context_rows) < count:
            raise ValueError("each environment requires a context and query contribution")
        for member in self.environments:
            if isinstance(member, EnvironmentWeightPlan):
                ReweightedEnvironmentRecipe(self.base, member)
            elif (
                member.base != self.base
                or member.mode != "population"
                or any(
                    type(c) not in (HardIntervention, SoftIntervention)
                    for c in member.interventions
                )
                or any(c.node in {i for i, _ in self.base.target} for c in member.interventions)
            ):
                raise ValueError(
                    "assembly intervention requires same base, fresh population and non-label nodes"
                )
        parameters, storage = function_record_cost(self, self.base.limits)
        working = self.base.admit()["estimated_working_bytes"]
        retained = 16 * count * self.task.rows
        for member in self.environments:
            if isinstance(member, EnvironmentWeightPlan):
                working += self.base.admit(evaluation_rows=member.pool_rows)[
                    "estimated_working_bytes"
                ]
                working += 128 * member.pool_rows * (self.task.features + len(self.base.target) + 8)
                retained += (
                    16 * member.pool_rows
                    + 4
                    * min(member.pool_rows, max(self.task.classes, member.regression_bins))
                    * self.task.features
                )
            else:
                working += member.admit()["estimated_working_bytes"]
        extra = 128 * count * self.task.rows * (self.task.features + len(self.base.target) + 8)
        if (
            parameters + retained > self.base.limits.parameters
            or working + extra + 4 * storage > self.base.limits.working_bytes
        ):
            raise ValueError("environment assembly exceeds aggregate source limits")

    @property
    def task(self) -> LinearRecipe:
        return self.base.task


def environment_assembly_from_dict(
    data: object, *, limits: CausalLimits
) -> EnvironmentAssemblyRecipe:
    admit_function_metadata(data, limits)
    fields = fitted_object(data, EnvironmentAssemblyRecipe)
    fields["base"] = functional_recipe_from_dict(fields["base"], limits=limits)
    members: list[EnvironmentWeightPlan | CausalInterventionRecipe] = []
    for raw in fitted_array(fields["environments"], 3):
        if type(raw) is not dict:
            raise ValueError("environment member requires an explicit object")
        raw = cast(dict[str, Any], raw)
        if raw.get("version") == "causal-intervention-v1":
            members.append(intervention_from_dict(raw, limits=limits))
        else:
            members.append(EnvironmentWeightPlan(**fitted_object(raw, EnvironmentWeightPlan)))
    fields["environments"] = tuple(members)
    return EnvironmentAssemblyRecipe(**fields)


def generate_environment_assembly(
    recipe: EnvironmentAssemblyRecipe, *, seed: int, task_id: int, device: str = "cpu"
) -> TrainingTask:
    if device != "cpu" or any(type(v) is not int or not 0 <= v < 2**63 for v in (seed, task_id)):
        raise ValueError("environment assembly requires CPU and bounded identities")
    count = len(recipe.environments) + 1
    seeds = [
        int(record_fingerprint(("environment-member-r0-v1", seed, task_id, i)), 16) % 2**63
        for i in range(count)
    ]
    members = [generate_functional_causal(recipe.base, seed=seeds[0], task_id=task_id)]
    for i, member in enumerate(recipe.environments, 1):
        if isinstance(member, EnvironmentWeightPlan):
            generated = generate_reweighted_environment(
                ReweightedEnvironmentRecipe(recipe.base, member), seed=seeds[i], task_id=task_id
            )
        else:
            generated = generate_intervened(member, seed=seeds[i], task_id=task_id)
        members.append(generated)
    support = [
        recipe.task.context_rows // count + int(i < recipe.task.context_rows % count)
        for i in range(count)
    ]
    queries = recipe.task.rows - recipe.task.context_rows
    query = [queries // count + int(i < queries % count) for i in range(count)]
    row_sources: list[tuple[int, int]] = []
    for key, counts in (("context_indices", support), ("query_indices", query)):
        for i, member in enumerate(members):
            row_sources.extend((i, int(row)) for row in getattr(member, key)[: counts[i]])
    tensors = {
        key: torch.stack([getattr(members[i], key)[row] for i, row in row_sources])
        for key in ("inputs", "targets", "scores")
    }
    config = asdict(recipe)
    source_id = record_fingerprint((config, seed, task_id))
    record = cast(dict[str, Any], json.loads(members[0].recipe_json))
    record.update(recipe=config, seed=seed, task_id=task_id)
    record["execution"]["implementation"] = recipe.version
    card = {
        "family": "environment_assembly",
        "environment_seeds": seeds,
        "support_counts": support,
        "query_counts": query,
        "row_sources": row_sources,
        "member_identities": [m.source_task_id for m in members],
        "member_rows_generated": [len(m.inputs) for m in members],
        "member_metadata": [json.loads(m.mechanism_json) for m in members],
        "allocation": recipe.allocation,
        "environment_ids_in_predictor": False,
        "score_semantics": "underlying member scores; mixture posterior not claimed",
    }
    return replace(
        members[0],
        source_task_id=source_id,
        episode_id=record_fingerprint((source_id, recipe.task.context_rows, recipe.task.split)),
        recipe_json=encode(record),
        mechanism_json=encode(card),
        inputs=tensors["inputs"],
        targets=tensors["targets"],
        scores=tensors["scores"],
        probabilities=None,
        context_indices=torch.arange(recipe.task.context_rows),
        query_indices=torch.arange(recipe.task.context_rows, recipe.task.rows),
    )
