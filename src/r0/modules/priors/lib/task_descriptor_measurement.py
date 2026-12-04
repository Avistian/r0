"""Task-design descriptors from graph structure and independent synthetic feature rows."""

import json
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch

from r0.modules.priors.lib.functional_causal import FunctionalCausalRecipe
from r0.modules.priors.lib.functional_causal_evaluation import (
    evaluate_functional_prefix,
    functional_rng,
)
from r0.modules.priors.lib.functional_prefix import FunctionalPrefix
from r0.modules.priors.lib.joint_point_realization import frozen_matrix
from r0.modules.priors.lib.representatives import record_fingerprint
from r0.modules.priors.lib.task_descriptor_selection import (
    TaskDescriptor,
    TaskDescriptorPlan,
    TaskDescriptorSelection,
    select_task_descriptors,
)
from r0.modules.priors.lib.weight_geometry import Matrix


@dataclass(frozen=True, slots=True)
class TaskDescriptorMeasurement:
    descriptor: TaskDescriptor
    ancestor_nodes: tuple[int, ...]
    edge_count: int
    longest_path: int
    calibration_features: Matrix
    feature_correlation: Matrix
    constant_features: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class MeasuredTaskSelection:
    measurements: tuple[TaskDescriptorMeasurement, ...]
    selection: TaskDescriptorSelection
    seed: int
    calibration_mode: str = "independent-synthetic-features-r0-v1"

    def validate_replay(self, candidates: tuple[FunctionalCausalRecipe, ...]) -> None:
        expected = select_descriptor_tasks(candidates, self.selection.plan, seed=self.seed)
        if json.dumps(asdict(self), sort_keys=True, allow_nan=False) != json.dumps(
            asdict(expected), sort_keys=True, allow_nan=False
        ):
            raise ValueError("task descriptor receipt differs from candidates or calibration")


def _measure(
    source: FunctionalCausalRecipe, plan: TaskDescriptorPlan, seed: int
) -> TaskDescriptorMeasurement:
    identity = record_fingerprint(asdict(source))
    graph_identity = record_fingerprint(tuple(asdict(node) for node in source.nodes))
    included = {i for i, _ in (*source.observed, *source.target)}
    for i in reversed(range(len(source.nodes))):
        if i in included:
            included.update(source.nodes[i].parents)
    ancestors = tuple(sorted(included))
    depths: dict[int, int] = {}
    edges = 0
    for i in ancestors:
        parents = source.nodes[i].parents
        edges += len(parents)
        depths[i] = 1 + max((depths[j] for j in parents), default=-1)
    longest = max(depths.values())
    denominator = len(ancestors) * (len(ancestors) - 1) / 2
    prefix = FunctionalPrefix(source.nodes, plan.calibration_rows, source.limits)

    def rng(*keys: object) -> np.random.Generator:
        return functional_rng(seed, 0, "task-descriptor-independent-r0-v1", graph_identity, *keys)

    values = evaluate_functional_prefix(prefix, rng=rng)
    features = torch.stack([values.states[i][:, j] for i, j in source.observed], dim=1).numpy()
    if not np.isfinite(features).all():
        raise ValueError("nonfinite descriptor calibration features; no retry")
    # Scale before centering so finite extreme features cannot overflow the mean.
    maximum = np.max(np.abs(features), axis=0)
    maximum[maximum == 0] = 1
    centered = features / maximum
    centered -= centered.mean(axis=0)
    norms = np.linalg.norm(centered, axis=0)
    constant = tuple(map(int, np.flatnonzero(norms == 0)))
    norms[norms == 0] = 1
    unit = centered / norms
    correlation = unit.T @ unit
    # Mathematical correlation is bounded; this only removes final dot-product roundoff.
    correlation = np.clip(correlation, -1.0, 1.0)
    width = features.shape[1]
    upper = np.triu_indices(width, k=1)
    redundancy = float(np.mean(np.abs(correlation[upper]))) if len(upper[0]) else 0.0
    descriptor = TaskDescriptor(
        identity,
        (
            edges / denominator if denominator else 0.0,
            longest / (len(ancestors) - 1) if len(ancestors) > 1 else 0.0,
            redundancy,
            len(constant) / width,
        ),
    )
    return TaskDescriptorMeasurement(
        descriptor,
        ancestors,
        edges,
        longest,
        frozen_matrix(features),
        frozen_matrix(correlation),
        constant,
    )


def select_descriptor_tasks(
    candidates: tuple[FunctionalCausalRecipe, ...], plan: TaskDescriptorPlan, *, seed: int
) -> MeasuredTaskSelection:
    """Select explicit task designs; target/query labels never enter descriptor scoring.

    Candidates remain ordinary supported frozen recipes. Generate selected indices
    with generate_task, save the receipt beside their archives, and replay-check it
    against the complete candidate tuple. This is an authored r0 selection policy.
    """
    if (
        type(plan) is not TaskDescriptorPlan
        or type(candidates) is not tuple
        or not plan.count <= len(candidates) <= 64
        or any(type(c) is not FunctionalCausalRecipe for c in candidates)
        or type(seed) is not int
        or not 0 <= seed < 2**63
    ):
        raise ValueError("descriptor task selection requires bounded frozen candidates and seed")
    # Admission is over the complete proposal set, before evaluating any candidate.
    cells = sum(plan.calibration_rows * c.task.features for c in candidates)
    state_cells = sum(
        plan.calibration_rows * sum(n.function.output_width for n in c.nodes) for c in candidates
    )
    pair_work = sum(plan.calibration_rows * c.task.features**2 for c in candidates)
    correlation_cells = sum(c.task.features**2 for c in candidates)
    parameters = sum(c.admit()["parameters"] for c in candidates)
    if (
        cells > 65536
        or state_cells > 1048576
        or pair_work > 16777216
        or correlation_cells > 262144
        or parameters > 1000000
    ):
        raise ValueError("descriptor candidates exceed aggregate calibration/work bounds")
    for source in candidates:
        FunctionalPrefix(source.nodes, plan.calibration_rows, source.limits)
    measured = tuple(_measure(source, plan, seed) for source in candidates)
    selected = select_task_descriptors(tuple(m.descriptor for m in measured), plan)
    return MeasuredTaskSelection(measured, selected, seed)


def measured_task_selection_from_dict(
    data: Any, candidates: tuple[FunctionalCausalRecipe, ...]
) -> MeasuredTaskSelection:
    """Reopen a JSON receipt by reconstructing its independent calibration and rank."""
    from r0.modules.priors.lib.causal_limits import CausalLimits
    from r0.modules.priors.lib.function_metadata import admit_function_metadata

    admit_function_metadata(data, CausalLimits())
    from r0.modules.priors.lib.fitted_tree_decoding import fitted_object

    fields = fitted_object(data, MeasuredTaskSelection)
    selection = fitted_object(fields["selection"], TaskDescriptorSelection)
    raw_plan = fitted_object(selection["plan"], TaskDescriptorPlan)
    for key in ("objectives", "directions", "weights", "scales"):
        raw_plan[key] = tuple(raw_plan[key])
    plan = TaskDescriptorPlan(**raw_plan)
    expected = select_descriptor_tasks(candidates, plan, seed=fields["seed"])
    if json.dumps(data, sort_keys=True, allow_nan=False) != json.dumps(
        asdict(expected), sort_keys=True, allow_nan=False
    ):
        raise ValueError("measured task selection JSON differs from retained candidates")
    return expected
