"""Explicit batch-index realism schedules; profile mixtures and range morphs stay distinct."""

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.function_metadata import admit_function_metadata
from r0.modules.priors.lib.observation_sequence import ObservationSequence
from r0.modules.priors.lib.realism_profile_realization import (
    realize_realism_profile,
    validate_realism_realization,
)
from r0.modules.priors.lib.realism_profiles import RANGE_FIELDS, RealismLayout, RealismProfile
from r0.modules.priors.lib.representatives import record_fingerprint

_LIMITS = CausalLimits()


@dataclass(frozen=True, slots=True)
class RealismSchedule:
    start: RealismProfile
    end: RealismProfile
    horizon: int
    kind: str
    coupling: str
    version: str = "r0-realism-schedule-v1"

    def __post_init__(self) -> None:
        if (
            type(self.start) is not RealismProfile
            or type(self.end) is not RealismProfile
            or type(self.horizon) is not int
            or not 1 <= self.horizon <= 100_000_000
            or self.kind not in ("linear", "cosine", "step")
            or self.coupling not in ("range-interpolation", "profile-mixture")
            or self.version != "r0-realism-schedule-v1"
        ):
            raise ValueError(
                "realism schedule requires explicit profiles, horizon, shape and coupling"
            )


def realize_realism_schedule(
    schedule: RealismSchedule,
    layout: RealismLayout,
    *,
    seed: int,
    batch_index: int,
    limits: CausalLimits = _LIMITS,
) -> tuple[ObservationSequence, dict[str, Any]]:
    if type(schedule) is not RealismSchedule or type(layout) is not RealismLayout:
        raise ValueError("realism schedule requires frozen schedule and layout")
    if any(type(v) is not int or not 0 <= v < 2**63 for v in (seed, batch_index)):
        raise ValueError("schedule seed/batch index must be bounded exact integers")
    progress = min(batch_index, schedule.horizon) / schedule.horizon
    alpha = (
        progress
        if schedule.kind == "linear"
        else 0.5 - 0.5 * math.cos(math.pi * progress)
        if schedule.kind == "cosine"
        else float(batch_index >= schedule.horizon)
    )
    draw = None
    if schedule.coupling == "profile-mixture":
        rng = np.random.default_rng(
            np.random.SeedSequence(
                [
                    0x52305343,
                    seed & 0xFFFFFFFF,
                    seed >> 32,
                    batch_index & 0xFFFFFFFF,
                    batch_index >> 32,
                ]
            )
        )
        draw = float(rng.random())
        profile = schedule.end if draw < alpha else schedule.start
    else:
        ranges: dict[str, Any] = {
            field: tuple(
                (1 - alpha) * a + alpha * b
                for a, b in zip(
                    getattr(schedule.start, field), getattr(schedule.end, field), strict=True
                )
            )
            for field in RANGE_FIELDS
        }
        profile = RealismProfile(schedule.start.name if alpha == 0 else schedule.end.name, **ranges)
    sequence, realized = realize_realism_profile(
        profile, layout, seed=seed, batch_index=batch_index, limits=limits
    )
    receipt = {
        "version": "r0-realism-schedule-realization-v1",
        "schedule": asdict(schedule),
        "layout": asdict(layout),
        "seed": seed,
        "batch_index": batch_index,
        "progress": progress,
        "alpha": alpha,
        "profile_selection_uniform": draw,
        "realization": realized,
        "training_step": "NOT_INFERRED_FROM_GENERATION_COUNT",
    }
    receipt["identity"] = record_fingerprint(receipt)
    return sequence, receipt


def validate_realism_schedule(
    receipt: dict[str, Any], *, limits: CausalLimits = _LIMITS
) -> ObservationSequence:
    admit_function_metadata(receipt, limits)
    try:
        data = dict(receipt["schedule"])
        for role in ("start", "end"):
            raw = dict(data[role])
            for field in RANGE_FIELDS:
                raw[field] = tuple(raw[field])
            data[role] = RealismProfile(**raw)
        schedule = RealismSchedule(**data)
        raw_layout = dict(receipt["layout"])
        for field in ("columns", "shortcut_columns"):
            raw_layout[field] = tuple(raw_layout[field])
        layout = RealismLayout(**raw_layout)
        declared = validate_realism_realization(receipt["realization"], limits=limits)
        sequence, expected = realize_realism_schedule(
            schedule,
            layout,
            seed=receipt["seed"],
            batch_index=receipt["batch_index"],
            limits=declared.limits,
        )
        if record_fingerprint(expected) != record_fingerprint(receipt):
            raise ValueError("realism schedule replay differs")
        return sequence
    except (KeyError, TypeError, OverflowError, RecursionError) as error:
        raise ValueError("malformed realism schedule realization") from error
