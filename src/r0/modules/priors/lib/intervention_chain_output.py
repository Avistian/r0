"""Generation retains the complete chain and original population row ownership."""

import json
from dataclasses import asdict, replace

from r0.modules.priors.lib.causal_intervention_execution import (
    InterventionExecution,
    intervention_execution,
)
from r0.modules.priors.lib.causal_intervention_generation import generate_intervened
from r0.modules.priors.lib.causal_intervention_records import CausalInterventionRecipe
from r0.modules.priors.lib.functional_causal import FunctionalCausalRecipe
from r0.modules.priors.lib.functional_causal_evaluation import generate_functional_causal
from r0.modules.priors.lib.intervention_chain_records import InterventionChain
from r0.modules.priors.lib.intervention_chain_runtime import chain_runtime
from r0.modules.priors.lib.representatives import encode, record_fingerprint
from r0.modules.priors.lib.training_task import TrainingTask


def generate_intervention_chain(
    chain: InterventionChain, *, seed: int, task_id: int, device: str = "cpu"
) -> TrainingTask:
    return generate_chain_with_trace(chain, seed=seed, task_id=task_id, device=device)[0]


def generate_chain_with_trace(
    chain: InterventionChain, *, seed: int, task_id: int, device: str = "cpu"
) -> tuple[TrainingTask, InterventionExecution, CausalInterventionRecipe]:
    """Share the actual cumulative execution with retained-row inspection."""
    chain.validate_replay()
    graph, runtime = chain_runtime(chain)
    assert runtime is not None
    if device != "cpu":
        raise ValueError("intervention chains currently support CPU execution only")
    execution = intervention_execution(runtime)
    if isinstance(graph, FunctionalCausalRecipe):
        assert isinstance(chain.origin, FunctionalCausalRecipe)
        task = generate_functional_causal(
            graph,
            seed=seed,
            task_id=task_id,
            device=device,
            execution=execution,
            calibration_recipe=chain.origin,
        )
    else:
        task = generate_intervened(
            runtime, seed=seed, task_id=task_id, device=device, execution=execution
        )
    record = json.loads(task.recipe_json)
    record["recipe"] = asdict(chain)
    record["execution"]["implementation"] = chain.version
    source = record_fingerprint((asdict(chain), seed, task_id))
    card = json.loads(task.mechanism_json)
    card["intervention"] = execution.metadata()
    card["intervention_chain"] = {
        "origin_id": record_fingerprint(asdict(chain.origin)),
        "chain_id": chain.identity,
        "steps": [
            {
                "parent_id": s.parent_id,
                "basis": s.basis,
                "selected": s.policy.selected,
                "bounds": [asdict(b) for b in s.policy.bounds],
            }
            for s in chain.steps
        ],
        "precedence": "Later writes replace matching locations; equation edits retain clamps.",
    }
    result = replace(
        task,
        source_task_id=source,
        episode_id=record_fingerprint((source, chain.task.split, chain.task.context_rows)),
        recipe_json=encode(record),
        mechanism_json=encode(card),
    )
    return result, execution, runtime
