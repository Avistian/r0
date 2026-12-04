"""Declared-continuous regression targets remapped by context-only empirical quantiles."""

from dataclasses import asdict, dataclass
from typing import Any

import torch

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.generation_errors import GenerationResourceError
from r0.modules.priors.lib.quantile_map import fit_quantile_map

_LIMITS = CausalLimits()


@dataclass(frozen=True, slots=True)
class SupportQuantileTargetPlan:
    source_domain: str
    declaration: str
    source_units: str = "unspecified"
    version: str = "support-quantile-target-r0-v1"

    def __post_init__(self) -> None:
        if (
            self.version != "support-quantile-target-r0-v1"
            or self.source_domain not in ("continuous", "discrete", "unknown")
            or any(
                type(v) is not str or not v.strip() or len(v) > 256
                for v in (self.declaration, self.source_units)
            )
        ):
            raise ValueError("quantile target requires an explicit source-domain declaration")


def apply_support_quantile_target(
    plan: SupportQuantileTargetPlan,
    targets: torch.Tensor,
    context_indices: torch.Tensor,
    *,
    task_type: str,
    limits: CausalLimits = _LIMITS,
) -> tuple[torch.Tensor, dict[str, Any]]:
    if type(plan) is not SupportQuantileTargetPlan or type(limits) is not CausalLimits:
        raise ValueError("quantile target requires its bounded plan")
    if task_type != "regression" or plan.source_domain != "continuous":
        raise ValueError(
            "regression quantile adaptation requires declared continuous origin; "
            "discrete/unknown refuses"
        )
    if (
        type(targets) is not torch.Tensor
        or targets.device.type != "cpu"
        or targets.dtype != torch.float64
        or targets.ndim != 1
        or not 1 <= len(targets) <= 20000
        or not bool(torch.isfinite(targets).all())
        or type(context_indices) is not torch.Tensor
        or context_indices.device.type != "cpu"
        or context_indices.dtype != torch.int64
        or context_indices.ndim != 1
        or not 1 <= len(context_indices) <= len(targets)
        or bool(torch.any(context_indices < 0))
        or bool(torch.any(context_indices >= len(targets)))
        or len(set(int(i) for i in context_indices)) != len(context_indices)
    ):
        raise ValueError(
            "quantile target requires finite scalar values and unique valid context indices"
        )
    if 65536 + 128 * targets.numel() > limits.working_bytes:
        raise GenerationResourceError("quantile target workspace exceeds limits")
    calibration = targets[context_indices].detach().numpy()
    fitted = fit_quantile_map(calibration, kind="quantile-uniform")
    output = torch.tensor(fitted.apply(targets.detach().numpy()), dtype=torch.float64)
    return output, {
        "fitted": asdict(fitted),
        "context_indices": tuple(int(i) for i in context_indices),
        "source_domain": plan.source_domain,
        "declaration": plan.declaration,
        "output_units": "empirical-context-quantile",
        "ties": "preserved-at-midrank",
        "tails": "outside-context-range-maps-to-zero-or-one",
    }
