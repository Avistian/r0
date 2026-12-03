"""Original/parent/current traces execute retained row forests and cumulative surgery."""

from collections.abc import Callable, Sequence
from dataclasses import asdict, replace
from typing import Any

import torch

from r0.modules.priors.lib.causal_intervention_execution import intervention_execution
from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.converted_causal_records import ConvertedCausalRecipe
from r0.modules.priors.lib.functional_causal import FunctionalCausalRecipe
from r0.modules.priors.lib.functional_causal_evaluation import functional_rng
from r0.modules.priors.lib.intervention_chain_records import ChainOrigin
from r0.modules.priors.lib.native_vector_records import NativeVectorRecipe
from r0.modules.priors.lib.population_chain_decoding import population_chain_from_dict
from r0.modules.priors.lib.population_chain_output import generate_population_chain
from r0.modules.priors.lib.population_chain_records import PopulationInterventionChain
from r0.modules.priors.lib.population_chain_runtime import evaluate_population_chain
from r0.modules.priors.lib.population_graph_inspection import retained_population_graph_steps
from r0.modules.priors.lib.population_task_semantics import (
    population_task_record,
    validate_population_task,
)
from r0.modules.priors.lib.recursive_population_graph_records import RecursivePopulationGraph
from r0.modules.priors.lib.target_inspection import target_steps
from r0.modules.priors.lib.training_task import TrainingTask


def population_chain_steps(
    task: TrainingTask,
    indices: Sequence[int],
    add: Callable[..., None],
    *,
    limits: CausalLimits | None,
) -> dict[str, Any]:
    from r0.modules.priors.lib.generate import generate_task
    from r0.modules.priors.lib.population_inspection_dispatch import population_inspection_steps

    record = population_task_record(task)
    cap = limits or CausalLimits()
    chain = population_chain_from_dict(record["recipe"], limits=cap)
    identity = {"seed": record["seed"], "task_id": record["task_id"]}
    expected = generate_population_chain(chain, **identity)
    validate_population_task(task, expected, record)
    if task.missing_mask is not None or task.observation_truth is not None:
        raise ValueError("Row chain inspection does not support observation wrappers")
    rows = list(indices)

    def scoped(scope: str) -> Callable[..., None]:
        def emit(key: str, label: str, parents: list[str], *args: Any) -> None:
            add(
                f"{scope}:{key}",
                f"{scope.title()}: {label}",
                [f"{scope}:{p}" for p in parents],
                *args,
            )

        return emit

    origin = generate_task(chain.source, **identity)
    origin_scope = scoped("origin")
    population_inspection_steps(origin, indices, origin_scope, limits=cap)
    # Calibrated source traces prefix their raw population nodes with original-.
    raw_prefix = "" if isinstance(chain.source, RecursivePopulationGraph) else "original-"
    observed_step(origin, chain.original.request.base, rows, origin_scope, raw_prefix)
    if len(chain.steps) == 1:
        parent = origin
        parent_scope = scoped("parent")
        population_inspection_steps(parent, indices, parent_scope, limits=cap)
        observed_step(parent, chain.original.request.base, rows, parent_scope, raw_prefix)
    else:
        parent_chain = replace(chain, steps=chain.steps[:-1])
        parent = generate_population_chain(parent_chain, **identity)
        emit_prefix(parent_chain, parent, rows, scoped("parent"))
    emit_prefix(chain, expected, rows, scoped("current"))
    return {
        "version": "generation-graph-v1",
        "kind": "row_population_intervention_chain",
        "episode_id": task.episode_id,
        "rows": rows,
        "component": None,
        "component_count": 0,
        "chain": {
            "chain_id": chain.identity,
            "parent_id": chain.steps[-1].parent_id,
            "basis": chain.steps[-1].basis,
            "steps": len(chain.steps),
            "origin_episode_id": origin.episode_id,
            "parent_episode_id": parent.episode_id,
            "current_episode_id": task.episode_id,
            "scope": (
                "Actual original row-owned forests, cumulative clamps and fixed "
                "original calibration; no query fit."
            ),
        },
    }


def observed_step(
    task: TrainingTask,
    runtime: ChainOrigin,
    rows: list[int],
    add: Callable[..., None],
    prefix: str = "",
) -> None:
    if isinstance(runtime, ConvertedCausalRecipe):
        parents = [
            f"dag-{r.node}-capture:{r.capture}:value" if r.capture else f"dag-{r.node}-readout"
            for r in runtime.observed
        ]
    elif isinstance(runtime, NativeVectorRecipe):
        parents = [f"dag-{node}-value:{channel}" for node, channel in runtime.observed]
    else:
        parents = [f"dag-{node}-readout" for node, _ in runtime.observed]
    add(
        "inputs",
        "Observed channels",
        list(dict.fromkeys(prefix + p for p in parents)),
        "select retained observed channels in original row order",
        task.inputs[rows],
        {"original_rows": rows},
    )


def emit_prefix(
    chain: PopulationInterventionChain,
    task: TrainingTask,
    rows: list[int],
    add: Callable[..., None],
) -> None:
    evaluation, change = evaluate_population_chain(
        chain.original, tuple(s.policy for s in chain.steps), chain.steps[-1].samples
    )
    runtime = change.effective_runtime()
    calibrated = not isinstance(chain.source, RecursivePopulationGraph)

    def structural(key: str, label: str, parents: list[str], *args: Any) -> None:
        prefix = "structural-" if calibrated else ""
        add(prefix + key, label, [prefix + p for p in parents], *args)

    retained_population_graph_steps(
        evaluation.task,
        rows,
        structural,
        base=chain.original,
        runtime=runtime,
        change=change,
        result=evaluation,
    )
    observed_step(task, runtime, rows, add, "structural-" if calibrated else "")
    if isinstance(chain.source, RecursivePopulationGraph):
        return
    calibration = chain.source.calibration
    add(
        "fit-statistics",
        "Original independent target fit",
        [],
        "retained center and scale; no query fit",
        torch.tensor((calibration.center, calibration.scale), dtype=torch.float64),
        {
            **asdict(calibration),
            "scope": "global fitting statistics, not selected rows",
            "row_labels": ["center", "scale"],
            "query_fit": False,
        },
    )
    functional = isinstance(runtime, FunctionalCausalRecipe)
    add(
        "signal",
        "Fixed calibrated target channels",
        ["structural-signal" if functional else "structural-target", "fit-statistics"],
        "apply retained original center and scale",
        task.scores[rows],
        {"query_fit": False},
    )
    if functional:
        execution = intervention_execution(change)
        targets = target_steps(
            asdict(runtime.task),
            task.scores[rows],
            rows,
            lambda key: execution.rng(
                lambda *keys: functional_rng(chain.original.seed, chain.original.task_id, *keys),
                key,
            ),
            add,
        )
        if not torch.equal(targets, task.targets[rows]):
            raise ValueError("Row chain calibrated target trace differs from complete replay")
    else:
        add(
            "target",
            "Calibrated numerical target",
            ["signal"],
            "select fixed calibrated target",
            task.targets[rows, None],
            {},
        )
