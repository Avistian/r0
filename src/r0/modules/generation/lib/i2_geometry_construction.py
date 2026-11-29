"""Fresh I2 proposal envelopes with task-addressed streams and frozen matching."""

import json
from dataclasses import asdict
from typing import Any

import numpy as np

from r0.modules import priors as p
from r0.modules.generation.lib.construction import GraphConstruction
from r0.modules.priors.lib.generator_snapshot import snapshot_generator
from r0.modules.priors.lib.i2_geometry_output import (
    i2_geometry_from_dict,
    i2_geometry_request_from_dict,
)

_ENGINES = ("PCG64", "PCG64DXSM", "Philox", "SFC64", "MT19937")


def i2_controls(construction: GraphConstruction, limits: p.CausalLimits):
    raw = json.loads(construction.controls_json)
    if set(raw) != {"topology", "version", "task", "request", "engine"} or (
        raw["topology"] != "tabicl-i2-geometry"
        or raw["version"] != "i2-geometry-construction-r0-v1"
        or raw["engine"] not in _ENGINES
    ):
        raise ValueError("I2 construction requires complete known controls")
    request = i2_geometry_request_from_dict(raw["request"], limits=limits)
    if json.dumps(raw["task"], sort_keys=True) != json.dumps(
        asdict(request.geometry.task), sort_keys=True
    ):
        raise ValueError("I2 construction task differs from its geometry template")
    return request, raw["engine"]


def i2_streams(construction: GraphConstruction, engine: str, *, seed: int, task_id: int):
    if any(type(value) is not int or not 0 <= value < 2**63 for value in (seed, task_id)):
        raise ValueError("I2 construction requires exact task identities")
    streams: list[np.random.Generator] = []
    for role in range(4):
        entropy = [0x49324745, 1, role]
        for value in (construction.seed, seed, task_id):
            entropy.extend((value & 0xFFFFFFFF, value >> 32))
        streams.append(
            np.random.Generator(getattr(np.random, engine)(np.random.SeedSequence(entropy)))
        )
    return tuple(streams)


def construct_i2_geometry(
    construction: GraphConstruction, limits: p.CausalLimits, *, seed: int, task_id: int
):
    request, engine = i2_controls(construction, limits)
    streams = i2_streams(construction, engine, seed=seed, task_id=task_id)
    return p.sample_i2_geometry(
        request,
        named_rng=streams[0],
        raw_rng=streams[1],
        calibration_rng=streams[2],
        fit_rng=streams[3],
    )


def i2_record_matches(record: dict[str, Any], request: Any, task_id: int) -> bool:
    limits = request.causal_limits or p.CausalLimits()
    expected, engine = i2_controls(request.construction, limits)
    try:
        recipe = i2_geometry_from_dict(record["recipe"], limits=limits)
        initial = tuple(
            snapshot_generator(rng, byte_limit=expected.proposals.raw_limits.state_bytes)
            for rng in i2_streams(request.construction, engine, seed=request.seed, task_id=task_id)
        )
        return (
            type(record["seed"]) is int
            and record["seed"] == request.seed
            and type(record["task_id"]) is int
            and record["task_id"] == task_id
            and recipe.request == expected
            and recipe.initial == initial
        )
    except (ValueError, KeyError, TypeError, AttributeError):
        return False
