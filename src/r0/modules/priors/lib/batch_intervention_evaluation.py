"""Evaluate changed descendants with original fits, root rows and innovation draws."""

import torch

from r0.modules.priors.lib.batch_intervention_records import BatchGraphIntervention
from r0.modules.priors.lib.batch_typed_graph import TypedBatchGraphPass
from r0.modules.priors.lib.categorical_converter import CategoricalEmission
from r0.modules.priors.lib.causal_intervention_records import HardIntervention, SoftIntervention
from r0.modules.priors.lib.frozen_function_evaluation import evaluate_admitted_function
from r0.modules.priors.lib.joint_root_realization import (
    JointRootRealization,
)
from r0.modules.priors.lib.node_pipeline import PipelineEvaluation


def evaluate_batch_intervention(recipe: BatchGraphIntervention):
    batch = recipe.source.batch
    typed = isinstance(batch, TypedBatchGraphPass)
    plans = batch.plan.mechanisms.nodes if typed else batch.plan.nodes
    states: list[torch.Tensor] = []
    readouts: list[torch.Tensor] = []
    categories: dict[int, CategoricalEmission] = {}
    prior = batch.request.pipeline_prior if typed else batch.pipeline_prior
    for i, (plan, node) in enumerate(zip(plans, batch.nodes, strict=True)):
        changes = tuple(c for c in recipe.interventions if c.node == i)
        if not plan.parents:
            if not isinstance(node.mechanism, JointRootRealization):
                raise ValueError("batch root requires retained root outputs")
            value = torch.tensor(node.mechanism.outputs, dtype=torch.float64)
        else:
            if isinstance(node.mechanism, JointRootRealization):
                raise ValueError("batch descendant cannot carry a root realization")
            function = next(
                (c.function for c in changes if isinstance(c, SoftIntervention)),
                node.mechanism.function,
            )
            assert function is not None
            incoming = torch.cat([states[p] for p in plan.parents], dim=1)
            value = evaluate_admitted_function(function, incoming)
        evaluation = PipelineEvaluation(node.pipeline, i, None)
        state = evaluation.before_noise(value)
        if typed:
            for capture in (c for c in batch.categories if c.node == i):
                converter = capture.fitted.converter
                uniforms = (
                    torch.tensor(capture.uniforms, dtype=torch.float64)
                    if capture.uniforms
                    else None
                )
                emission = converter.apply(
                    state[:, converter.start : converter.stop], uniforms=uniforms
                )
                state[:, converter.start : converter.stop] = emission.state
                categories[capture.variable] = emission
        if prior.gaussian_noise:
            role = "typed-batch-structural-noise" if typed else "batch-structural-noise"
            draw = next(r for r in batch.raw[node.raw_start : node.raw_stop] if r.role == role)
            state = state + node.plan.sigma * torch.tensor(draw.array(), dtype=torch.float64)
        state, readout = evaluation.finish(state)
        for change in changes:
            if isinstance(change, HardIntervention):
                values = torch.tensor(change.values, dtype=torch.float64)
                if change.location in ("state", "state_and_readout"):
                    state[:, list(change.channels)] = values
                if change.location in ("readout", "state_and_readout"):
                    readout[:, list(change.channels)] = values
        if not torch.isfinite(state).all() or not torch.isfinite(readout).all():
            raise ValueError("nonfinite batch intervention; no resampling")
        states.append(state)
        readouts.append(readout)
    if typed:
        spans = (*batch.plan.layout.spans[0], *batch.plan.layout.spans[1])
        columns = [
            categories[j].categories.to(torch.float64)
            if j in categories
            else readouts[node][:, start]
            for j, (node, start, _) in enumerate(spans)
        ]
        inputs = torch.stack(columns[:-1], dim=1)
        target = len(columns) - 1
        scores = categories[target].scores if target in categories else columns[-1][:, None]
        targets = categories[target].categories if target in categories else columns[-1]
        probabilities = categories[target].probabilities if target in categories else None
    else:
        inputs = torch.stack([readouts[i][:, j] for i, j in batch.request.observed], dim=1)
        scores = torch.stack([readouts[i][:, j] for i, j in batch.request.target], dim=1)
        targets, probabilities = None, None
    return inputs, scores, targets, probabilities, states, readouts
