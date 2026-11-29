"""Regression target normalization fitted only on the designated support rows."""

from typing import Any

import torch

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.support_moments import SupportMomentSpec, apply_support_moments
from r0.modules.priors.lib.target_transform import (
    SupportTargetTransformPlan,
    apply_target_transform,
)

_LIMITS = CausalLimits()


def apply_support_target_transform(
    plan: SupportTargetTransformPlan,
    targets: torch.Tensor,
    context_indices: torch.Tensor,
    *,
    task_type: str,
    limits: CausalLimits = _LIMITS,
) -> tuple[torch.Tensor, dict[str, Any]]:
    if (
        type(plan) is not SupportTargetTransformPlan
        or type(targets) is not torch.Tensor
        or task_type != "regression"
        or targets.ndim != 1
    ):
        raise ValueError(
            "support target transform requires scalar regression targets and explicit plan"
        )
    values, calibration = apply_support_moments(
        (SupportMomentSpec(0, clip_sigma=plan.clip_sigma, scale_floor=plan.scale_floor),),
        targets[:, None],
        context_indices,
        limits=limits,
    )
    output = values[:, 0]
    if plan.post is not None:
        output = torch.tensor(
            apply_target_transform(plan.post, output.numpy(), task_type=task_type, limits=limits)
        )
    return output, calibration
