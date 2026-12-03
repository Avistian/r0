"""Dispatch retained construction envelopes before tracing their generated child."""

from collections.abc import Sequence
from typing import Any

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.edge_innovation_output import edge_innovation_trace
from r0.modules.priors.lib.gamma_converted_output import gamma_converted_trace
from r0.modules.priors.lib.training_task import TrainingTask
from r0.modules.priors.lib.typed_topology_output import typed_topology_trace


def construction_envelope_trace(
    version: object,
    task: TrainingTask,
    indices: Sequence[int],
    *,
    limits: CausalLimits | None,
    component: int | None,
    column_start: int,
) -> dict[str, Any] | None:
    if version == "population-xgboost-intervention-chain-r0-v1":
        from r0.modules.priors.lib.population_xgboost_chain_inspection import (
            explain_population_xgboost_chain,
        )

        return explain_population_xgboost_chain(
            task, indices, component=component, column_start=column_start, limits=limits
        )
    if version == "sampled-population-xgboost-policy-r0-v1":
        from r0.modules.priors.lib.population_xgboost_policy_inspection import (
            explain_population_xgboost_policy,
        )

        return explain_population_xgboost_policy(
            task, indices, component=component, column_start=column_start, limits=limits
        )
    if version == "sampled-batch-intervention-policy-v1":
        from r0.modules.priors.lib.batch_policy_output import explain_sampled_batch_policy

        return explain_sampled_batch_policy(
            task, indices, component=component, column_start=column_start, limits=limits
        )
    if version == "matched-batch-graph-intervention-v1":
        from r0.modules.priors.lib.batch_intervention_inspection import explain_batch_intervention

        return explain_batch_intervention(
            task, indices, component=component, column_start=column_start, limits=limits
        )
    if version == "direct-forest-task-realized-r0-v1":
        from r0.modules.priors.lib.direct_forest_inspection import explain_direct_forest

        return explain_direct_forest(
            task, indices, component=component, column_start=column_start, limits=limits
        )
    if version == "diverse-observation-recipe-r0-v1":
        from r0.modules.priors.lib.diverse_observation_output import diverse_observation_trace

        if component is not None:
            raise ValueError("diverse observation envelope has no composite child")
        return diverse_observation_trace(
            task, indices, limits=limits or CausalLimits(), column_start=column_start
        )
    if version == "shared-population-graph-r0-v1":
        from r0.modules.priors.lib.shared_fit_output import shared_population_trace

        if component is not None:
            raise ValueError("shared fit envelope has no composite child")
        return shared_population_trace(
            task, indices, limits=limits or CausalLimits(), column_start=column_start
        )
    if version == "probability-forest-request-r0-v1":
        from r0.modules.priors.lib.probability_forest_inspection import probability_forest_trace

        if component is not None:
            raise ValueError("probability forest has no composite child")
        return probability_forest_trace(
            task, indices, limits=limits or CausalLimits(), column_start=column_start
        )
    if version not in (
        "sampled-typed-topology-r0-v1",
        "sampled-typed-parent-topology-r0-v1",
        "sampled-gamma-converted-r0-v1",
        "sampled-edge-innovations-r0-v1",
    ):
        return None
    if component is not None:
        raise ValueError("construction envelope has no composite children")
    trace = (
        edge_innovation_trace
        if version == "sampled-edge-innovations-r0-v1"
        else gamma_converted_trace
        if version == "sampled-gamma-converted-r0-v1"
        else typed_topology_trace
    )
    return trace(task, indices, limits=limits or CausalLimits(), column_start=column_start)
