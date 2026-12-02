"""Explicit fresh-source adapters whose archived checks do not refit learned functions."""

import json
from dataclasses import asdict, replace
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from r0.modules import priors as p
from r0.modules.priors.lib.generator_snapshot import snapshot_generator
from r0.modules.priors.lib.sampled_graph_decoding import decode_joint_function_prior

if TYPE_CHECKING:
    from r0.modules.generation.lib.requests import RunRequest

DYNAMIC_VERSION = "source-quality-retry-r0-v2"


def admit_dynamic_source(raw: dict[str, Any]) -> str:
    construction = raw.get("construction")
    if type(construction) is not dict:
        raise ValueError("dynamic quality source requires explicit construction")
    construction = cast(dict[str, Any], construction)
    if type(construction.get("controls_json")) is not str:
        raise ValueError("dynamic quality source requires serialized construction controls")
    controls = json.loads(construction["controls_json"])
    topology = controls.get("topology")
    if topology == "sampled-converted":
        if set(controls) != {"topology", "request"}:
            raise ValueError("quality converted source requires complete request controls")
    elif topology == "sampled-native":
        if "composition" in controls:
            raise ValueError("quality native subset excludes parent-composition reducers")
        for raw_prior in (controls["function_prior"], controls["root_prior"]["function"]):
            prior = decode_joint_function_prior(raw_prior)
            if any(
                prior.family(slot) not in ("lin", "quad", "gp") for slot in prior.request().choices
            ):
                raise ValueError(
                    "quality native subset permits only lin/quad/GP-RFF primitives; "
                    "fitted families require frozen adapter"
                )
    else:
        raise ValueError(
            "dynamic quality source supports sampled-converted or non-fitted sampled-native"
        )
    return topology


def addressed_construction(source: "RunRequest", outer: "RunRequest", task_id: int, index: int):
    assert source.construction is not None
    assert outer.construction is not None
    rng = np.random.default_rng(
        np.random.SeedSequence(
            [
                0x514D454348,
                source.construction.seed,
                outer.construction.seed,
                outer.seed,
                task_id,
                index,
            ]
        )
    )
    return replace(source.construction, seed=int(rng.integers(0, 2**63)))


def fresh_quality_source(source: "RunRequest", task_id: int) -> p.TrainingTask:
    if source.observation is not None:
        raw = fresh_quality_source(replace(source, observation=None), task_id)
        return source.observation.apply(raw, source.causal_limits or p.CausalLimits())
    return _fresh_raw(source, task_id)


def _fresh_raw(source: "RunRequest", task_id: int) -> p.TrainingTask:
    from r0.modules.generation.lib.requests import generate_requested

    if (
        source.construction is None
        or json.loads(source.construction.controls_json)["topology"] != "sampled-converted"
    ):
        return generate_requested(source, task_id)
    limits = source.causal_limits or p.CausalLimits()
    graph = source.construction.build(limits, episode_seed=source.seed, task_id=task_id)
    if type(graph) is not p.SampledConvertedGraph:
        raise ValueError("quality converted construction returned a different envelope")
    return p.generate_frozen_converted(graph, seed=source.seed, task_id=task_id, limits=limits)


def replay_quality_source(
    record: dict[str, Any], source: "RunRequest", task_id: int
) -> p.TrainingTask:
    from r0.modules.generation.lib.quality_retry import canonical
    from r0.modules.generation.lib.requests import record_matches

    limits = source.causal_limits or p.CausalLimits()
    if source.observation is not None:
        raw_record = dict(record)
        raw_record.pop("observation", None)
        raw = replay_quality_source(raw_record, replace(source, observation=None), task_id)
        task = source.observation.apply(raw, limits)
        if task.recipe_json != canonical(record):
            raise ValueError("quality observed candidate differs from retained ordered stages")
        return task
    if (
        source.construction is None
        or json.loads(source.construction.controls_json)["topology"] != "sampled-converted"
    ):
        if not record_matches(record, source, task_id):
            raise ValueError("quality candidate differs from effective source")
        task = p.generate_task(
            p.recipe_from_dict(record["recipe"], limits=limits), seed=source.seed, task_id=task_id
        )
        return replace(task, recipe_json=canonical(record))
    controls = json.loads(source.construction.controls_json)
    expected_request = p.converted_request_from_dict(
        {**controls["request"], "limits": asdict(limits)}, limits=limits
    )
    graph = p.converted_graph_from_dict_frozen(record["recipe"], limits=limits)
    streams = [
        np.random.default_rng(s) for s in np.random.SeedSequence(source.construction.seed).spawn(4)
    ]
    expected_initial = tuple(
        snapshot_generator(rng, byte_limit=expected_request.raw_limits.state_bytes)
        for rng in streams
    )
    if canonical((asdict(graph.request), tuple(asdict(s) for s in graph.initial))) != canonical(
        (asdict(expected_request), tuple(asdict(s) for s in expected_initial))
    ):
        raise ValueError("quality converted source request or initial construction streams differ")
    task = p.generate_frozen_converted(graph, seed=source.seed, task_id=task_id, limits=limits)
    if task.recipe_json != canonical(record):
        raise ValueError("quality converted candidate identity or emission metadata differs")
    return task
