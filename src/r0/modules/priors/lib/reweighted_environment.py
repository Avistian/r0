"""Versioned synthetic environment generation; selection statistics never reach a learner."""

import json
from dataclasses import asdict, dataclass, replace
from typing import Any, cast

import numpy as np
import torch

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.environment_weights import EnvironmentWeightPlan, environment_weights
from r0.modules.priors.lib.fitted_tree_decoding import fitted_object
from r0.modules.priors.lib.function_metadata import admit_function_metadata
from r0.modules.priors.lib.functional_causal import FunctionalCausalRecipe
from r0.modules.priors.lib.functional_causal_decoding import functional_recipe_from_dict
from r0.modules.priors.lib.functional_causal_evaluation import generate_functional_causal
from r0.modules.priors.lib.joint_function_admission import function_record_cost
from r0.modules.priors.lib.linear import LinearRecipe
from r0.modules.priors.lib.representatives import encode, record_fingerprint
from r0.modules.priors.lib.training_task import TrainingTask


@dataclass(frozen=True, slots=True)
class ReweightedEnvironmentRecipe:
    source: FunctionalCausalRecipe
    plan: EnvironmentWeightPlan
    version: str = "reweighted-environment-r0-v1"

    def __post_init__(self) -> None:
        if (
            self.version != "reweighted-environment-r0-v1"
            or type(self.source) is not FunctionalCausalRecipe
            or type(self.plan) is not EnvironmentWeightPlan
            or self.source.task.features > 64
            or self.source.task.rows > 4096
        ):
            raise ValueError("reweighted environment requires bounded frozen numeric source")
        report = self.source.admit(evaluation_rows=self.plan.pool_rows)
        parameters, storage = function_record_cost(self, self.source.limits)
        extra = (
            128
            * (self.plan.pool_rows + self.task.rows)
            * (self.task.features + len(self.source.target) + 8)
        )
        if (
            parameters
            + 16 * (self.plan.pool_rows + self.task.rows)
            + 4
            * min(self.plan.pool_rows, max(self.task.classes, self.plan.regression_bins))
            * self.task.features
            > self.source.limits.parameters
            or report["estimated_working_bytes"] + extra + 4 * storage
            > self.source.limits.working_bytes
        ):
            raise ValueError("environment pool and retained weights exceed source limits")

    @property
    def task(self) -> LinearRecipe:
        return self.source.task


def reweighted_environment_from_dict(
    data: object, *, limits: CausalLimits
) -> ReweightedEnvironmentRecipe:
    admit_function_metadata(data, limits)
    fields = fitted_object(data, ReweightedEnvironmentRecipe)
    fields["source"] = functional_recipe_from_dict(fields["source"], limits=limits)
    fields["plan"] = EnvironmentWeightPlan(**fitted_object(fields["plan"], EnvironmentWeightPlan))
    return ReweightedEnvironmentRecipe(**fields)


def generate_reweighted_environment(
    recipe: ReweightedEnvironmentRecipe, *, seed: int, task_id: int, device: str = "cpu"
) -> TrainingTask:
    if device != "cpu" or any(type(v) is not int or not 0 <= v < 2**63 for v in (seed, task_id)):
        raise ValueError("environment generation requires explicit CPU and bounded identities")
    pool_seed = (
        int(record_fingerprint(("environment-pool-r0-v1", seed, task_id, recipe.plan.seed)), 16)
        % 2**63
    )
    controls = replace(
        recipe.task, rows=recipe.plan.pool_rows, context_rows=recipe.plan.pool_rows // 2
    )
    pool_source = replace(recipe.source, task=controls)
    pool = generate_functional_causal(pool_source, seed=pool_seed, task_id=task_id)
    receipt = environment_weights(
        pool.inputs.numpy(), pool.targets.numpy().astype(np.float64), pool.task_type, recipe.plan
    )
    receipt["plan"] = asdict(recipe.plan)
    rng = np.random.default_rng(np.random.SeedSequence([seed, task_id, recipe.plan.seed, 0x544152]))
    rows = rng.choice(
        recipe.plan.pool_rows,
        size=recipe.task.rows,
        replace=True,
        p=np.asarray(receipt["weights"], dtype=np.float64),
    )
    selected = torch.tensor(rows, dtype=torch.int64)
    split_rng = np.random.default_rng(
        np.random.SeedSequence([seed, task_id, recipe.plan.seed, recipe.task.split, 0x544153])
    )
    partition = torch.tensor(split_rng.permutation(recipe.task.rows), dtype=torch.int64)
    record = cast(dict[str, Any], json.loads(pool.recipe_json))
    record.update(recipe=asdict(recipe), seed=seed, task_id=task_id)
    record["execution"]["implementation"] = recipe.version
    source_config = asdict(recipe)
    source_config["source"]["task"] = {
        k: v
        for k, v in source_config["source"]["task"].items()
        if k not in ("context_rows", "split")
    }
    source_id = record_fingerprint((source_config, seed, task_id))
    card = {
        "family": "reweighted_environment",
        "environment_weights": receipt,
        "pool_seed": pool_seed,
        "pool_task_id": task_id,
        "selected_rows": rows.tolist(),
        "source_identity": record_fingerprint(asdict(recipe.source)),
        "score_semantics": "underlying source scores; shifted posterior not claimed",
        "duplicates": len(rows) - len(set(map(int, rows))),
        "sampling": "with-replacement",
        "fit_scope": "independent synthetic candidate pool, not learner preprocessing",
    }
    return replace(
        pool,
        source_task_id=source_id,
        episode_id=record_fingerprint((source_id, recipe.task.context_rows, recipe.task.split)),
        recipe_json=encode(record),
        mechanism_json=encode(card),
        inputs=pool.inputs[selected],
        targets=pool.targets[selected],
        scores=pool.scores[selected],
        probabilities=None,
        context_indices=partition[: recipe.task.context_rows],
        query_indices=partition[recipe.task.context_rows :],
    )
