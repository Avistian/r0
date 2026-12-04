"""Generate cumulative row-bound surgery with original target calibration and full lineage."""

import json
from dataclasses import asdict, replace

from r0.modules.priors.lib.causal_intervention_execution import intervention_execution
from r0.modules.priors.lib.functional_causal import FunctionalCausalRecipe
from r0.modules.priors.lib.functional_causal_evaluation import functional_rng
from r0.modules.priors.lib.population_calibrated_output import apply_population_calibration
from r0.modules.priors.lib.population_chain_decoding import population_chain_from_dict
from r0.modules.priors.lib.population_chain_records import PopulationInterventionChain
from r0.modules.priors.lib.population_chain_runtime import evaluate_population_chain
from r0.modules.priors.lib.recursive_population_graph_output import population_graph_task
from r0.modules.priors.lib.recursive_population_graph_records import RecursivePopulationGraph
from r0.modules.priors.lib.representatives import encode, record_fingerprint
from r0.modules.priors.lib.training_task import TrainingTask


def generate_population_chain(
    recipe: PopulationInterventionChain, *, seed: int, task_id: int, device: str = "cpu"
) -> TrainingTask:
    if (
        device != "cpu"
        or any(type(v) is not int for v in (seed, task_id))
        or (seed, task_id) != (recipe.original.seed, recipe.original.task_id)
    ):
        raise ValueError("Row chain requires exact original row identity and CPU replay")
    valid = population_chain_from_dict(asdict(recipe), limits=recipe.limits)
    evaluation, runtime = evaluate_population_chain(
        valid.original,
        tuple(s.policy for s in valid.steps),
        valid.steps[-1].samples,
    )
    config = asdict(valid)
    task = population_graph_task(valid.original, evaluation, config=config)
    calibration = None
    if not isinstance(valid.source, RecursivePopulationGraph):
        execution = intervention_execution(runtime)
        scores, targets, probabilities, classes = apply_population_calibration(
            task,
            valid.source.calibration,
            adapter=valid.task
            if isinstance(valid.original.request.base, FunctionalCausalRecipe)
            else None,
            rng=lambda key: execution.rng(lambda *keys: functional_rng(seed, task_id, *keys), key),
        )
        task = replace(
            task, scores=scores, targets=targets, probabilities=probabilities, classes=classes
        )
        calibration = asdict(valid.source.calibration)
    return replace(
        task,
        mechanism_json=encode(
            {
                "family": "row_population_intervention_chain",
                "version": valid.version,
                "original": json.loads(task.mechanism_json),
                "chain_id": valid.identity,
                "source_fingerprint": record_fingerprint(asdict(valid.source)),
                "parent_id": valid.steps[-1].parent_id,
                "calibration": calibration,
                "query_fit": False,
                "active_forests": [
                    {"node": b.node, "initial": s.initial.digest, "final": s.final.digest}
                    for b, s in zip(valid.original.bindings, valid.steps[-1].samples, strict=True)
                ],
                "step_basis": [s.basis for s in valid.steps],
                "notice": (
                    "Whole row-owned forests, cumulative clamps and fixed original "
                    "calibration; no forest refits."
                ),
            }
        ),
    )
