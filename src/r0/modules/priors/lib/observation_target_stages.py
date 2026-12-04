"""Prepare independent target stages before joint feature-target observation layers."""

from typing import TYPE_CHECKING, Any

import torch

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.support_quantile_target import SupportQuantileTargetPlan
from r0.modules.priors.lib.target_mixture_noise import TargetMixtureNoisePlan
from r0.modules.priors.lib.target_noise import TargetNoisePlan
from r0.modules.priors.lib.target_noise_observation import observe_targets
from r0.modules.priors.lib.target_transform import SupportTargetTransformPlan, TargetTransformPlan
from r0.modules.priors.lib.target_transform_observation import transform_observed_targets

if TYPE_CHECKING:
    from r0.modules.priors.lib.training_task import TrainingTask


def prepare_target_observations(
    task: "TrainingTask",
    *,
    seed: int,
    source: dict[str, Any],
    limits: CausalLimits,
    target_transform: TargetTransformPlan
    | SupportTargetTransformPlan
    | SupportQuantileTargetPlan
    | None,
    target_noise: TargetNoisePlan | TargetMixtureNoisePlan | None,
) -> tuple[torch.Tensor, torch.Tensor | None, dict[str, Any]]:
    targets, probabilities = task.targets, task.probabilities
    records: dict[str, Any] = {}
    if target_transform is not None:
        targets, records["target_transform"] = transform_observed_targets(
            target_transform,
            targets,
            context_indices=task.context_indices,
            task_type=task.task_type,
            limits=limits,
            source_origin=task.target_origin,
            feature_width=task.inputs.shape[1],
        )
    if target_noise is not None:
        targets, probabilities, records["target_noise"] = observe_targets(
            target_noise,
            targets,
            probabilities,
            classes=len(task.classes),
            seed=seed,
            source=source,
            limits=limits,
            source_origin=task.target_origin,
            feature_width=task.inputs.shape[1],
        )
    return targets, probabilities, records


def original_target_origin(record: dict[str, Any], fallback: str) -> str:
    for stage in ("target_transform", "target_noise", "confounding"):
        if stage in record:
            return record[stage]["source_target_origin"]
    return fallback
