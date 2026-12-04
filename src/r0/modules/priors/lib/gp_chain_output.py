"""Execute cumulative GP surgery with actual roots and the original frozen target fit."""

import json
from dataclasses import asdict, replace

from r0.modules.priors.lib.causal_intervention_execution import (
    InterventionExecution,
    intervention_execution,
)
from r0.modules.priors.lib.causal_intervention_generation import generate_intervened
from r0.modules.priors.lib.causal_intervention_records import CausalInterventionRecipe
from r0.modules.priors.lib.gp_chain_decoding import gp_chain_from_dict
from r0.modules.priors.lib.gp_chain_records import GPInterventionChain
from r0.modules.priors.lib.gp_root_dags import GPRootDAGRecipe
from r0.modules.priors.lib.gp_root_intervention_output import apply_gp_source_calibration
from r0.modules.priors.lib.intervention_chain_runtime import fold_chain_runtime
from r0.modules.priors.lib.representatives import encode, record_fingerprint
from r0.modules.priors.lib.training_task import TrainingTask


def generate_gp_chain(
    recipe: GPInterventionChain, *, seed: int, task_id: int, device: str = "cpu"
) -> TrainingTask:
    return generate_gp_chain_with_trace(recipe, seed=seed, task_id=task_id, device=device)[0]


def generate_gp_chain_with_trace(
    recipe: GPInterventionChain, *, seed: int, task_id: int, device: str = "cpu"
) -> tuple[TrainingTask, InterventionExecution, CausalInterventionRecipe]:
    """Return the exact generation execution for retained-row inspection."""
    if (
        device != "cpu"
        or any(type(v) is not int for v in (seed, task_id))
        or (seed, task_id) != (recipe.original.source.seed, recipe.original.source.task_id)
    ):
        raise ValueError("GP chain requires exact original identity and CPU replay")
    valid = gp_chain_from_dict(asdict(recipe), limits=recipe.limits)
    _, runtime = fold_chain_runtime(valid.original.base, tuple(s.policy for s in valid.steps))
    execution = intervention_execution(runtime)
    roots = replace(valid.original, source=valid.steps[-1].population).context()
    task = generate_intervened(
        runtime, seed=seed, task_id=task_id, execution=execution, root_populations=roots
    )
    task = apply_gp_source_calibration(task, valid.source, execution, seed=seed, task_id=task_id)
    config = asdict(valid)
    record = json.loads(task.recipe_json)
    record["recipe"] = config
    record["execution"]["implementation"] = valid.version
    identity = record_fingerprint((config, seed, task_id))
    result = replace(
        task,
        recipe_json=encode(record),
        source_task_id=identity,
        episode_id=record_fingerprint((identity, valid.task.split, valid.task.context_rows)),
        mechanism_json=encode(
            {
                "family": "gp_intervention_chain",
                "version": valid.version,
                "original": json.loads(task.mechanism_json),
                "source_id": record_fingerprint(asdict(valid.source)),
                "chain_id": valid.identity,
                "parent_id": valid.steps[-1].parent_id,
                "population_id": valid.steps[-1].population.population_id,
                "original_population_id": valid.original.source.population_id,
                "basis": [s.basis for s in valid.steps],
                "bindings": [asdict(b) for b in valid.original.bindings],
                "calibration": None
                if isinstance(valid.source, GPRootDAGRecipe)
                else asdict(valid.source.calibration),
                "steps": [
                    {
                        "parent_id": s.parent_id,
                        "basis": s.basis,
                        "selected": s.policy.selected,
                        "bounds": [asdict(b) for b in s.policy.bounds],
                        "reference_population_id": None
                        if s.reference_population is None
                        else s.reference_population.population_id,
                        "population_id": s.population.population_id,
                    }
                    for s in valid.steps
                ],
                "query_fit": False,
            }
        ),
    )
    return result, execution, runtime
