"""Deterministic regression target maps with explicit units and no fitted statistics."""

from dataclasses import dataclass
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.generation_errors import GenerationResourceError
from r0.modules.priors.lib.measurement_observation import measurement_stages_from_dict
from r0.modules.priors.lib.measurement_pipeline import MeasurementStage, draw_measurements
from r0.modules.priors.lib.support_moments import SupportMomentSpec
from r0.modules.priors.lib.support_quantile_target import SupportQuantileTargetPlan

_DEFAULT = CausalLimits()
_KINDS = frozenset(
    ("affine", "signed-power", "signed-log1p", "tanh", "sin", "exp", "clip", "round")
)


@dataclass(frozen=True, slots=True)
class TargetTransformPlan:
    stages: tuple[MeasurementStage, ...]
    source_units: str = "unspecified"
    observed_units: str = "unspecified"
    version: str = "r0-regression-target-transform-v1"

    def __post_init__(self) -> None:
        if (
            self.version != "r0-regression-target-transform-v1"
            or type(self.stages) is not tuple
            or not 1 <= len(self.stages) <= 32
            or any(
                type(stage) is not MeasurementStage
                or stage.kind not in _KINDS
                or stage.columns != (0,)
                for stage in self.stages
            )
        ):
            raise ValueError("target transforms require bounded deterministic scalar stages")
        if any(
            type(unit) is not str or not unit.strip() or len(unit) > 128
            for unit in (self.source_units, self.observed_units)
        ):
            raise ValueError("target units require nonempty bounded labels")


@dataclass(frozen=True, slots=True)
class SupportTargetTransformPlan:
    scale_floor: float = 1e-8
    clip_sigma: float | None = None
    post: TargetTransformPlan | None = None
    source_units: str = "unspecified"
    version: str = "support-regression-target-transform-v1"

    def __post_init__(self) -> None:
        if (
            self.version != "support-regression-target-transform-v1"
            or (self.post is not None and type(self.post) is not TargetTransformPlan)
            or type(self.source_units) is not str
            or not 1 <= len(self.source_units) <= 256
        ):
            raise ValueError("invalid support target transform plan")
        SupportMomentSpec(0, clip_sigma=self.clip_sigma, scale_floor=self.scale_floor)


# Shared target-stage contract used by observation request/evaluation seams.
type RegressionTargetPlan = (
    TargetTransformPlan | SupportTargetTransformPlan | SupportQuantileTargetPlan
)


def target_transform_from_dict(
    data: Any,
) -> RegressionTargetPlan:
    if type(data) is not dict:
        raise ValueError("target transform requires object fields")
    raw = dict(cast(dict[str, Any], data))
    if raw.get("version") == "support-quantile-target-r0-v1":
        if set(raw) - {"version", "source_domain", "declaration", "source_units"}:
            raise ValueError("quantile target fields differ")
        return SupportQuantileTargetPlan(**raw)
    if raw.get("version") == "support-regression-target-transform-v1":
        if raw.keys() - {"version", "scale_floor", "clip_sigma", "post", "source_units"}:
            raise ValueError("support target transform fields differ")
        if raw.get("post") is not None:
            post = raw["post"]
            if (
                type(post) is not dict
                or cast(dict[str, Any], post).get("version", "r0-regression-target-transform-v1")
                != "r0-regression-target-transform-v1"
            ):
                raise ValueError("support target post-map must be an unfitted transform")
            raw["post"] = target_transform_from_dict(post)
        return SupportTargetTransformPlan(**raw)
    if "stages" not in raw or raw.keys() - {"stages", "source_units", "observed_units", "version"}:
        raise ValueError("target transform fields differ")
    raw["stages"] = measurement_stages_from_dict(raw["stages"])
    return TargetTransformPlan(**raw)


def apply_target_transform(
    plan: TargetTransformPlan,
    targets: NDArray[np.float64],
    *,
    task_type: str,
    limits: CausalLimits = _DEFAULT,
) -> NDArray[np.float64]:
    """Return fresh values; keep original values and units for privileged replay.

    This maps observed regression labels, not a latent structural equation or
    class codes. It fits no statistics and consumes no caller random stream.
    Clipping, rounding, periodic maps and zero scaling can discard information;
    finite floating-point arithmetic can also lose precision for other maps.
    """
    if task_type != "regression":
        raise ValueError("target transforms require regression, never category codes")
    if (
        type(plan) is not TargetTransformPlan
        or type(limits) is not CausalLimits
        or type(targets) is not np.ndarray
        or targets.dtype != np.float64
        or targets.ndim != 1
        or not 1 <= len(targets) <= 20000
    ):
        raise ValueError("target transforms require a bounded float64 vector and explicit plan")
    if 65536 + targets.size * 128 > limits.working_bytes:
        raise GenerationResourceError("target transform workspace exceeds limits")
    # All admitted stages are deterministic. Reuse measurement arithmetic and
    # validation, without exposing or advancing any source/observation RNG.
    result = draw_measurements(
        plan.stages, targets[:, None], rng=np.random.default_rng(0), limits=limits
    )
    return result.values[:, 0].copy()
