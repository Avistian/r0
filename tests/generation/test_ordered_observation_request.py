"""Ordered observation controls share offline, resume and online production routes."""

import json
from dataclasses import asdict, replace
from pathlib import Path

import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.generation.lib.online_coverage import OnlineCoverageStream
from r0.modules.generation.lib.online_state import OnlineStreamState
from r0.modules.generation.lib.online_stream import OnlineDatasetStream
from r0.modules.generation.lib.requests import generate_requested, record_matches


def request() -> g.RunRequest:
    sequence = p.ObservationSequence(
        (
            p.MeasurementObservationStage(
                (p.MeasurementStage("gaussian-noise", (0,), parameters=(("scale", 0.2),)),)
            ),
            p.MomentObservationStage((p.SupportMomentSpec(0),)),
        )
    )
    return g.RunRequest(
        p.LinearRecipe(rows=16, context_rows=8, features=2, signal_features=2, active_features=2),
        seed=30,
        count=3,
        start=7,
        max_seconds=30,
        max_bytes=8_000_000,
        group_size=1,
        observation=g.OrderedObservationRequest.from_sequence(sequence, seed=42),
    )


def test_canonical_and_readable_request_roundtrip():
    run = request()
    data = json.loads(json.dumps(asdict(run)))
    assert g.request_from_dict(data) == run
    assert isinstance(run.observation, g.OrderedObservationRequest)
    data["observation"]["sequence"] = json.loads(data["observation"].pop("sequence_json"))
    assert g.request_from_dict(data) == run
    data["observation"]["sequence_json"] = run.observation.sequence_json
    with pytest.raises(ValueError, match="never both"):
        g.request_from_dict(data)


def test_offline_resume_request_binding_and_public_inspection(tmp_path: Path):
    run = request()
    result = g.run_generation(run, tmp_path)
    assert (result.completed, result.failed) == (3, 0)
    paths = sorted(tmp_path.rglob("data-*.zip"))
    original = [path.read_bytes() for path in paths]
    resumed = g.run_generation(run, tmp_path)
    assert resumed.attempted == 0
    assert original == [path.read_bytes() for path in paths]
    saved = next(g.load_group(paths[0]))
    assert record_matches(json.loads(saved.recipe_json), run, 7)
    assert isinstance(run.observation, g.OrderedObservationRequest)
    changed = replace(run, observation=replace(run.observation, seed=43))
    assert not record_matches(json.loads(saved.recipe_json), changed, 7)
    restored = run.observation.validate(saved, p.CausalLimits())
    assert restored.observation_truth is None
    assert p.explain_generation(saved, [15, 0, 15])["target_max_error"] == 0


def test_online_reorder_resume_and_coverage_match_offline():
    run = request()
    with OnlineDatasetStream(run, workers=2) as stream:
        first = next(stream)
        stream.acknowledge(first.task_id)
        replay = next(stream)
        checkpoint = OnlineStreamState.from_dict(stream.state_dict())
    with OnlineDatasetStream(run, workers=1, state=checkpoint) as stream:
        item = next(stream)
        assert item.task_id == replay.task_id
        assert item.task.recipe_json == replay.task.recipe_json
        assert torch.equal(item.task.inputs, generate_requested(run, item.task_id).inputs)
        stream.acknowledge(item.task_id)
    campaign = g.CoveragePlan(
        (g.CoverageStratum("ordered", replace(run, count=1, start=0), weight=1),),
        total=3,
        start=7,
        shard_size=1,
        require_fresh=False,
    )
    with OnlineCoverageStream(campaign, workers=2) as stream:
        for item in stream:
            assert torch.equal(item.task.inputs, generate_requested(run, item.task_id).inputs)
            stream.acknowledge(item.task_id)


def test_literal_driver_request_is_bound_in_record_matching():
    sequence = p.ObservationSequence(
        (p.MaskObservationStage(p.MissingnessPlan("mnar-latent", (0,))),)
    )
    obs = g.OrderedObservationRequest.from_sequence(
        sequence,
        seed=42,
        latent=tuple(float(i) for i in range(16)),
        latent_provenance="authored row values",
    )
    run = replace(request(), observation=obs)
    task = generate_requested(run, 7)
    assert record_matches(json.loads(task.recipe_json), run, 7)
    changed = replace(run, observation=replace(obs, latent=tuple(float(i + 1) for i in range(16))))
    assert not record_matches(json.loads(task.recipe_json), changed, 7)
    assert obs.validate(task, p.CausalLimits()).observation_truth is None
