"""Bind every full-function primitive to its keyed streams without refitting functions."""

from dataclasses import dataclass
from typing import Any

import numpy as np

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.i2_raw_bindings import FrozenRawBindings
from r0.modules.priors.lib.joint_operation_registry import JointOperationRegistry
from r0.modules.priors.lib.raw_draw_records import RawDrawLimits, RawDrawRecord


@dataclass(frozen=True, slots=True)
class _Request:
    limits: CausalLimits


@dataclass(frozen=True, slots=True)
class _Admission:
    raw_limits: RawDrawLimits


@dataclass(frozen=True, slots=True)
class _Source:
    realizations: tuple[Any, ...]
    raw: tuple[RawDrawRecord, ...]
    registry: JointOperationRegistry
    request: _Request
    admission: _Admission


def validate_full_function_custody(
    realization: Any,
    raw: tuple[RawDrawRecord, ...],
    registry: JointOperationRegistry,
    *,
    streams: dict[str, np.random.Generator],
    limits: CausalLimits,
) -> None:
    source = _Source(
        (realization,),
        raw,
        registry,
        _Request(limits),
        _Admission(RawDrawLimits(numbers=limits.parameters, working_bytes=limits.working_bytes)),
    )
    bindings = FrozenRawBindings(source)
    for index, draw in enumerate(raw):
        if draw.sequence != index or draw.stream not in streams:
            raise ValueError("full hyperprior raw record has wrong sequence or stream")
        rng = streams[draw.stream]
        bindings.validate_primitive(index, rng)
        draw.replay(rng)
    if bindings.covered != set(range(len(raw))):
        raise ValueError("full hyperprior raw draws lack complete frozen-function ownership")
