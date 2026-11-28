"""Replayable deterministic target measurement receipts, separate from noise."""

from dataclasses import asdict
from typing import Any

import torch

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.generation_errors import GenerationResourceError
from r0.modules.priors.lib.representatives import record_fingerprint
from r0.modules.priors.lib.target_transform import TargetTransformPlan, apply_target_transform


def transform_observed_targets(
    plan: TargetTransformPlan,
    targets: torch.Tensor,
    *,
    task_type: str,
    limits: CausalLimits,
    source_origin: str,
    feature_width: int,
) -> tuple[torch.Tensor, dict[str, Any]]:
    if (
        type(targets) is not torch.Tensor
        or targets.device.type != "cpu"
        or targets.dtype != torch.float64
        or source_origin not in ("adapter-v1", "native-variable-v1")
    ):
        raise ValueError("target transform requires CPU float64 source regression targets")
    if 65536 + 128 * targets.numel() * (feature_width + 1) > limits.working_bytes:
        raise GenerationResourceError("combined target transform workspace exceeds limits")
    values = apply_target_transform(
        plan, targets.detach().numpy(), task_type=task_type, limits=limits
    )
    return torch.tensor(values), {
        "plan": asdict(plan),
        "binding": record_fingerprint(
            (asdict(plan), tuple(float(v) for v in targets.detach().numpy()))
        ),
        "source_target_origin": source_origin,
    }
