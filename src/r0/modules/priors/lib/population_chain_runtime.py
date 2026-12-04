"""Actual cumulative execution preserves every bound forest despite identity-soft hooks."""

from collections.abc import Sequence

import torch

from r0.modules.priors.lib.causal_intervention_execution import intervention_execution
from r0.modules.priors.lib.intervention_chain_records import ChainPolicyReceipt
from r0.modules.priors.lib.intervention_chain_runtime import fold_chain_runtime
from r0.modules.priors.lib.native_causal import NativeCausalRecipe
from r0.modules.priors.lib.native_vector_records import NativeVectorRecipe
from r0.modules.priors.lib.recursive_forest_sampling import SampledRecursiveForest
from r0.modules.priors.lib.recursive_population_graph_records import RecursivePopulationGraph
from r0.modules.priors.lib.recursive_population_graph_runtime import evaluate_population_runtime
from r0.modules.priors.lib.typed_policy_request import TypedInterventionPolicyRequest


def evaluate_population_chain(
    original: RecursivePopulationGraph,
    policies: Sequence[ChainPolicyReceipt],
    samples: tuple[SampledRecursiveForest, ...],
):
    bound = {b.node for b in original.bindings}
    if any(law.node in bound for p in policies for law in p.request.parameter_laws):
        raise ValueError("Row chain soft laws cannot edit forest placeholders or refit forests")
    graph, runtime = fold_chain_runtime(original.request.base, policies)
    execution = intervention_execution(runtime) if policies else None
    result = evaluate_population_runtime(
        original.request,
        {b.node: s for b, s in zip(original.bindings, samples, strict=True)},
        runtime=graph,
        execution=execution,
        disabled=frozenset(),
        seed=original.seed,
        task_id=original.task_id,
    )
    return result, runtime


def population_chain_arrays(
    request: TypedInterventionPolicyRequest,
    stages: dict[int, dict[str, torch.Tensor]],
) -> list[torch.Tensor | None]:
    values: list[torch.Tensor | None] = []
    for address in request.locations:
        if address.vocabulary(request.graph.nodes[address.node]):
            values.append(None)
            continue
        stage = stages[address.node]
        if isinstance(request.graph, NativeVectorRecipe):
            values.append(stage[f"value:{address.variable}"][:, None])
        elif isinstance(request.graph, NativeCausalRecipe):
            values.append(stage["readout"])
        else:
            values.append(
                stage["readout" if address.location == "readout" else "state"][:, address.channels]
            )
    return values
