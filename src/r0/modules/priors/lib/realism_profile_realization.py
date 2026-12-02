"""Compile an authored profile into ordinary replayable observation controls."""

from dataclasses import asdict
from typing import Any

import numpy as np

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.function_metadata import admit_function_metadata
from r0.modules.priors.lib.generator_snapshot import snapshot_generator
from r0.modules.priors.lib.latent_confounding import LatentConfoundingPlan
from r0.modules.priors.lib.measurement_pipeline import MeasurementStage
from r0.modules.priors.lib.missingness import MissingnessPlan
from r0.modules.priors.lib.observation_sequence import (
    ConfoundingObservationStage,
    MaskObservationStage,
    MeasurementObservationStage,
    MomentObservationStage,
    ObservationSequence,
    ObservationStage,
    QueryShiftObservationStage,
    SupportShortcutObservationStage,
)
from r0.modules.priors.lib.observation_sequence_decoding import (
    observation_sequence_from_dict,
    observation_sequence_record,
)
from r0.modules.priors.lib.query_shift import QueryShiftSpec
from r0.modules.priors.lib.realism_profiles import RANGE_FIELDS, RealismLayout, RealismProfile
from r0.modules.priors.lib.representatives import record_fingerprint
from r0.modules.priors.lib.support_moments import SupportMomentSpec
from r0.modules.priors.lib.support_shortcuts import SupportShortcutPlan

_LIMITS = CausalLimits()


def realize_realism_profile(
    profile: RealismProfile,
    layout: RealismLayout,
    *,
    seed: int,
    batch_index: int,
    limits: CausalLimits = _LIMITS,
) -> tuple[ObservationSequence, dict[str, Any]]:
    if (
        type(profile) is not RealismProfile
        or type(layout) is not RealismLayout
        or type(limits) is not CausalLimits
    ):
        raise ValueError("realism realization requires explicit frozen controls")
    if any(type(v) is not int or not 0 <= v < 2**63 for v in (seed, batch_index)):
        raise ValueError("realism seed/batch index must be bounded exact integers")
    if 8192 + 1024 * (len(layout.columns) + len(layout.shortcut_columns)) > limits.working_bytes:
        raise ValueError("realism controls exceed workspace limits")
    rng = np.random.default_rng(
        np.random.SeedSequence(
            [0x52305250, seed & 0xFFFFFFFF, seed >> 32, batch_index & 0xFFFFFFFF, batch_index >> 32]
        )
    )
    initial = snapshot_generator(rng)
    uniforms = rng.random(len(RANGE_FIELDS))
    sampled = {
        field: float(
            getattr(profile, field)[0]
            + u * (getattr(profile, field)[1] - getattr(profile, field)[0])
        )
        for field, u in zip(RANGE_FIELDS, uniforms, strict=True)
    }
    tickets = rng.random(len(layout.shortcut_columns))
    selected = tuple(
        c
        for c, u in zip(layout.shortcut_columns, tickets, strict=True)
        if u < sampled["shortcut_fraction"]
    )
    stages: list[ObservationStage] = [
        MomentObservationStage(tuple(SupportMomentSpec(c) for c in layout.columns))
    ]
    if sampled["tail_scale"]:
        stages.append(
            MeasurementObservationStage(
                (
                    MeasurementStage(
                        "student-noise",
                        layout.columns,
                        (("df", layout.student_df), ("scale", sampled["tail_scale"])),
                    ),
                )
            )
        )
    if sampled["confounding"]:
        strength = sampled["confounding"]
        stages.append(
            ConfoundingObservationStage(
                LatentConfoundingPlan(
                    layout.columns, ((strength,) * len(layout.columns),), (strength,)
                )
            )
        )
    if selected:
        stages.append(
            SupportShortcutObservationStage(
                SupportShortcutPlan(
                    selected,
                    sampled["shortcut_strength"],
                    layout.query_multiplier,
                    layout.shortcut_noise,
                )
            )
        )
    if sampled["shift"]:
        stages.append(
            QueryShiftObservationStage(
                tuple(QueryShiftSpec(c, offset=sampled["shift"]) for c in layout.columns)
            )
        )
    if sampled["missing_rate"]:
        stages.append(
            MaskObservationStage(
                MissingnessPlan("mcar", layout.columns, probability=sampled["missing_rate"])
            )
        )
    sequence = ObservationSequence(tuple(stages), limits)
    receipt = {
        "version": "r0-realism-realization-v1",
        "profile": asdict(profile),
        "layout": asdict(layout),
        "seed": seed,
        "batch_index": batch_index,
        "uniforms": [float(u) for u in uniforms],
        "sampled": sampled,
        "shortcut_tickets": [float(u) for u in tickets],
        "shortcut_columns": list(selected),
        "initial": asdict(initial),
        "final": asdict(snapshot_generator(rng)),
        "sequence": observation_sequence_record(sequence),
        "source_law": "AUTHORED_UNIFORM_RANGES_NOT_SOURCE_DEFAULTS",
    }
    receipt["identity"] = record_fingerprint(receipt)
    return sequence, receipt


def validate_realism_realization(
    receipt: dict[str, Any], *, limits: CausalLimits = _LIMITS
) -> ObservationSequence:
    admit_function_metadata(receipt, limits)
    try:
        profile_data = dict(receipt["profile"])
        for field in RANGE_FIELDS:
            profile_data[field] = tuple(profile_data[field])
        profile = RealismProfile(**profile_data)
        layout_data = dict(receipt["layout"])
        for field in ("columns", "shortcut_columns"):
            layout_data[field] = tuple(layout_data[field])
        layout = RealismLayout(**layout_data)
        sequence = observation_sequence_from_dict(receipt["sequence"], limits=limits)
        replay, expected = realize_realism_profile(
            profile,
            layout,
            seed=receipt["seed"],
            batch_index=receipt["batch_index"],
            limits=sequence.limits,
        )
        if record_fingerprint(expected) != record_fingerprint(receipt):
            raise ValueError("realism realization replay differs")
        return replay
    except (KeyError, TypeError, OverflowError, RecursionError) as error:
        raise ValueError("malformed realism realization") from error
