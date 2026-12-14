"""Public ordinary graph receipts distinguish sampled and effective edges."""

import json
from dataclasses import replace

import numpy as np
import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p

PROFILE = "bounded-fanin-v1"
VERSION = "geometry-graph-bounded-fanin-v1"


def _request(profile: str, seed: int = 173) -> g.RunRequest:
    entry = g.production_family_components(profile=profile)["graph/lin"]
    return g.dataset_family_request(
        task=p.LinearRecipe(),
        shape=p.TabICLShapeOptions(min_features=8, max_features=8, max_seq_len=64),
        mechanism=entry["mechanism"],
        seed=seed,
        count=1,
        causal_limits=p.CausalLimits(**entry["causal_limits"]),
    )


def test_fanin_preserves_sample_and_replays_bounded_mechanisms() -> None:
    original = g.generate_requested_task(_request("original"), 0).task
    request = _request(PROFILE)
    task = g.generate_requested_task(request, 0).task
    control = json.loads(original.recipe_json)["recipe"]
    recipe = json.loads(task.recipe_json)["recipe"]
    assert recipe["request"]["version"] == VERSION
    assert recipe["graph"]["admission"]["version"] == "joint-graph-admission-v2"
    assert control["graph"]["admission"]["version"] == "joint-graph-admission-v1"
    assert task.source_task_id != original.source_task_id
    for key in ("initial", "topology", "observations", "layout", "widths"):
        assert recipe[key] == control[key]
    sampled = recipe["topology"]["parents"]
    assert sampled == [[], [0], [1], [0, 1, 2], [0, 2, 3], [3, 4]]
    assert control["graph"]["request"]["parents"] == sampled
    effective = [[], [0], [1], [1, 2], [2, 3], [3, 4]]
    assert recipe["graph"]["request"]["parents"] == effective
    assert json.loads(task.mechanism_json)["fan_in"]["effective_parents"] == effective
    restored = p.recipe_from_dict(recipe, limits=request.causal_limits)
    replay = p.generate_task(restored, seed=173, task_id=0)
    assert torch.equal(task.inputs, replay.inputs)
    assert torch.equal(task.scores, replay.scores)
    assert torch.equal(task.targets, replay.targets)
    assert (
        p.explain_generation(replay, [0, 63], limits=request.causal_limits)["target_max_error"]
        < 1e-10
    )
    recipe["graph"]["request"]["parents"] = sampled
    with pytest.raises(ValueError, match="replay"):
        p.recipe_from_dict(recipe, limits=request.causal_limits)


def test_unpruned_seed_retains_every_draw_and_emitted_value() -> None:
    original = g.generate_requested_task(_request("original", seed=175), 0).task
    bounded = g.generate_requested_task(_request(PROFILE, seed=175), 0).task
    control = json.loads(original.recipe_json)["recipe"]
    recipe = json.loads(bounded.recipe_json)["recipe"]
    assert recipe["graph"]["request"]["parents"] == control["topology"]["parents"]
    assert recipe["final"] == control["final"]
    assert torch.equal(original.inputs, bounded.inputs)
    assert torch.equal(original.scores, bounded.scores)
    assert torch.equal(original.targets, bounded.targets)


def test_fanin_channel_bound_retains_whole_parents() -> None:
    request = _request(PROFILE)
    task = g.generate_requested_task(request, 0).task
    graph = p.recipe_from_dict(json.loads(task.recipe_json)["recipe"], limits=request.causal_limits)
    assert isinstance(graph, p.SampledGeometryGraph)

    def plan(channels: int) -> p.JointGraphRequest:
        widths = replace(
            graph.widths,
            prior=p.JointWidthPrior(1, 600),
            latent=tuple(channels - c for c in graph.widths.converter_channels),
        )
        return graph.request.graph_request(
            graph.topology.parents, graph.layout, widths, limits=graph.request.limits
        )

    assert plan(256).parents[3] == (1, 2)
    assert plan(257).parents[3] == (2,)
    assert plan(512).parents[3] == (2,)
    with pytest.raises(ValueError, match="exceeding 512"):
        plan(513)


def test_oversized_parent_refuses_without_advancing_sampling_streams() -> None:
    request = p.GeometryGraphRequest(
        p.CauchyGraphPrior(3, 1e100),
        p.LinearRecipe(),
        width_prior=p.JointWidthPrior(513, 514),
        version=VERSION,
    )
    streams = [np.random.default_rng(i) for i in range(4)]
    initial = [s.bit_generator.state for s in streams]
    with pytest.raises(ValueError, match="bounded fan-in at node 1"):
        p.sample_geometry_graph(
            request,
            named_rng=streams[0],
            raw_rng=streams[1],
            calibration_rng=streams[2],
            fit_rng=streams[3],
        )
    assert [s.bit_generator.state for s in streams] == initial


def test_fanin_profile_does_not_change_other_catalogs_or_authored_edges() -> None:
    original = g.production_family_components()
    profile = g.production_family_components(profile=PROFILE)
    assert original.keys() == profile.keys()
    for family, entry in profile.items():
        if (
            family.startswith("graph/")
            and not family.startswith("graph/parents-")
            and family not in ("graph/source-i2", "graph/pipeline")
        ):
            assert entry["production_profile"] == PROFILE
            assert entry["causal_limits"] == original[family]["causal_limits"]
            assert (
                entry["mechanism"]["construction"]["controls"]["source"].pop("version") == VERSION
            )
            assert entry["mechanism"] == original[family]["mechanism"]
        else:
            assert entry == original[family]
    with pytest.raises(ValueError, match="sampled topology"):
        p.GeometryGraphRequest(
            p.FixedParentTopology(((), (0,), (0, 1), (0, 1, 2))),
            p.LinearRecipe(),
            version=VERSION,
        )


def test_i2_cannot_prune_an_already_selected_proposal() -> None:
    entry = g.production_family_components()["graph/source-i2"]
    entry["mechanism"]["construction"]["controls"]["request"]["geometry"]["version"] = VERSION
    request = g.dataset_family_request(
        task=p.LinearRecipe(),
        shape=p.TabICLShapeOptions(min_features=8, max_features=8, max_seq_len=64),
        mechanism=entry["mechanism"],
        seed=173,
        count=1,
        causal_limits=p.CausalLimits(**entry["causal_limits"]),
    )
    with pytest.raises(ValueError, match="I2.*fan-in"):
        g.generate_requested_task(request, 0)
