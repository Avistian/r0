"""Fresh selector campaigns retain V11 identities and replay small real source draws."""

import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.generation.lib.campaign_diverse_observations import (
    diverse_observation_campaign_strata,
)
from r0.modules.generation.lib.coverage import fresh_source_request
from r0.modules.generation.lib.requests import generate_requested, record_matches
from r0.modules.priors.lib.construction_identity import construction_identity

LIMITS = p.CausalLimits(parameters=8_000_000, working_bytes=1024**3)
VERSION = "generator-campaign-candidate-v12"


def cells():
    return diverse_observation_campaign_strata(seed=30, minimum=1, limits=LIMITS, version=VERSION)


def test_v12_preserves_v11_and_lazily_plans_exact_100m(monkeypatch: pytest.MonkeyPatch):
    def forbidden(*args: Any, **kwargs: Any):
        pytest.fail("planning must not sample source mechanisms or datasets")

    monkeypatch.setattr(p, "sample_network", forbidden)
    monkeypatch.setattr(p, "select_diverse_network_observations", forbidden)
    monkeypatch.setattr(p, "generate_task", forbidden)
    previous = g.generator_campaign(
        version="generator-campaign-candidate-v11", causal_limits=LIMITS
    )
    current = g.generator_campaign(version=VERSION, causal_limits=LIMITS)
    old, new = ({s.key: s for s in plan.strata} for plan in (previous, current))
    assert len(new) == len(old) + 24 == 1636
    for key, before in old.items():
        after = new[key]
        assert before.request == after.request
        assert before.minimum == after.minimum
        assert before.weight == after.weight
        assert dict(before.tags) | {"campaign": VERSION} == dict(after.tags)
    assert all(fresh_source_request(new[key].request) for key in new.keys() - old.keys())
    assert sum(a.count for a in g.coverage_allocations(current)) == 100_000_000
    assert all(a.count >= 1000 for a in g.coverage_allocations(current))
    restored = g.coverage_plan_from_json(current.to_json())
    assert restored.to_json() == current.to_json()
    assert restored.identity == current.identity
    assert previous.identity != current.identity
    assert previous.to_json() != current.to_json()


@pytest.mark.parametrize("method", ["kmeans", "farthest-point"])
@pytest.mark.parametrize("task_type", ["regression", "binary", "multiclass"])
@pytest.mark.parametrize("shape", ["compact", "wider-noisy"])
def test_supported_cells_generate_independent_mechanisms_and_replay(
    method: str, task_type: str, shape: str
):
    architecture = "dense" if shape == "compact" else "residual"
    key = f"diverse-observation.{method}.{architecture}.{task_type}.{shape}"
    request = next(s.request for s in cells() if s.key == key)
    assert request.construction is not None
    controls = json.loads(request.construction.controls_json)
    first = request.construction.build(LIMITS, episode_seed=request.seed, task_id=0)
    second = request.construction.build(LIMITS, episode_seed=request.seed, task_id=1)
    assert isinstance(first, p.DiverseObservationRecipe)
    assert isinstance(second, p.DiverseObservationRecipe)
    assert first.source.nodes != second.source.nodes
    assert first.calibration != second.calibration
    expected_seed = construction_identity(
        controls, construction_seed=request.construction.seed, episode_seed=request.seed, task_id=0
    )["derived_seed"]
    assert first.seed == expected_seed
    task = generate_requested(request, 0)
    assert task.task_type == task_type
    assert isinstance(request.recipe, p.LinearRecipe)
    assert task.inputs.shape == (request.recipe.rows, request.recipe.features)
    record = json.loads(task.recipe_json)
    assert record_matches(record, request, 0)
    reopened = p.recipe_from_dict(record["recipe"], limits=LIMITS)
    assert isinstance(reopened, p.DiverseObservationRecipe)
    replay = p.generate_task(reopened, seed=request.seed, task_id=0)
    assert torch.equal(task.inputs, replay.inputs)
    assert torch.equal(task.targets, replay.targets)


def test_selector_coverage_saved_archive_and_resume(tmp_path: Path):
    selected = (cells()[0], cells()[-1])
    plan = g.CoveragePlan(selected, total=2, shard_size=1)
    for index in range(2):
        result = g.run_coverage_shard(plan, index, tmp_path)
        assert result.returncode == 0, result.stderr
    before = {p: p.read_bytes() for p in tmp_path.rglob("data-*.zip")}
    assert len(before) == 2
    for index in range(2):
        assert g.run_coverage_shard(plan, index, tmp_path).returncode == 0
    assert before == {p: p.read_bytes() for p in before}
    assert g.inspect_coverage(plan, tmp_path)["totals"]["committed"] == 2


@pytest.mark.parametrize(
    "mutation",
    [
        "frozen",
        "zero-weights",
        "erased",
        "activation-erased",
        "width",
        "native",
        "importance",
        "statistics-erased",
    ],
)
def test_frozen_invalid_and_erased_sources_are_not_fresh(mutation: str):
    request = cells()[1].request if mutation == "statistics-erased" else cells()[0].request
    assert request.construction is not None
    controls = json.loads(request.construction.controls_json)
    source = controls["source"]
    if mutation == "statistics-erased":
        source["statistics"]["importance"] = asdict(p.NetworkScalarPrior(low=0, high=0))
    elif mutation == "frozen":
        source["topology"] = "network-authored"
    elif mutation == "zero-weights":
        source["network_prior"]["weight_scale"] = 0
    elif mutation == "erased":
        source["network_prior"]["dropout"] = 1
    elif mutation == "activation-erased":
        source["network_prior"]["activations"] = [
            asdict(p.CausalActivation("identity", (("output_scale", 0.0),)))
        ]
        source["network_prior"]["bias_scale"] = 0
    elif mutation == "width":
        source["network_prior"]["widths"][-1] += 1
    elif mutation == "native":
        controls["selector"]["categorical"] = "native-codes"
    else:
        controls["source"] = {
            "topology": "network-innovations",
            "source": source,
            "statistics": None,
            "plan": asdict(p.NetworkInnovationPlan((None, None, None), importance=(0.0, 0.0))),
        }
    changed = replace(
        request, construction=replace(request.construction, controls_json=json.dumps(controls))
    )
    assert not fresh_source_request(changed)
    with pytest.raises(ValueError, match="independent-source"):
        g.CoveragePlan((g.CoverageStratum("invalid", changed),), total=1)


def test_frozen_diverse_recipe_does_not_become_fresh_through_task_ids():
    request = cells()[0].request
    assert request.construction is not None
    frozen = request.construction.build(LIMITS, episode_seed=request.seed, task_id=0)
    direct = replace(request, recipe=frozen, construction=None)
    assert not fresh_source_request(direct)
    assert not fresh_source_request(replace(direct, start=100))


def test_authored_non_erasing_innovation_plan_keeps_sampled_network_fresh():
    request = cells()[0].request
    assert request.construction is not None
    controls = json.loads(request.construction.controls_json)
    controls["source"] = {
        "topology": "network-innovations",
        "source": controls["source"],
        "statistics": None,
        "plan": asdict(p.NetworkInnovationPlan((None, None, None), importance=(1.0, 1.0))),
    }
    wrapped = replace(
        request, construction=replace(request.construction, controls_json=json.dumps(controls))
    )
    assert fresh_source_request(wrapped)
    assert generate_requested(wrapped, 0).inputs.shape == (32, 2)


def test_scalar_softmax_before_source_is_not_fresh():
    request = cells()[0].request
    assert request.construction is not None
    task = p.LinearRecipe(
        rows=32,
        context_rows=16,
        features=1,
        signal_features=1,
        active_features=1,
        task_type="multiclass",
        classes=3,
    )
    prior = p.NetworkSamplingRequest(
        1,
        (8, 3),
        families=("dense",),
        activations=(p.CausalActivation("softmax"),),
        placement="before",
        dropout=0,
        limits=LIMITS,
    )
    controls = json.loads(request.construction.controls_json)
    controls["task"] = asdict(task)
    controls["source"] = {
        "topology": "network",
        "task": asdict(task),
        "network_prior": asdict(prior),
        "root": asdict(p.JointRootBase("gaussian", 1)),
    }
    changed = replace(
        request,
        recipe=task,
        construction=replace(request.construction, controls_json=json.dumps(controls)),
    )
    generated = generate_requested(changed, 0)
    # Independent scalar-softmax identity: softmax([x]) == [1] for every root value.
    assert torch.equal(generated.inputs, generated.inputs[:1].expand_as(generated.inputs))
    assert not fresh_source_request(changed)


@pytest.mark.parametrize("placement", ["before", "after"])
def test_unused_scalar_output_activation_does_not_reject_valid_source(placement: str):
    request = cells()[0].request
    assert request.construction is not None
    task = p.LinearRecipe(
        rows=32, context_rows=16, features=3, signal_features=3, active_features=3
    )
    prior = p.NetworkSamplingRequest(
        3,
        (8, 1),
        families=("dense",),
        activations=(p.CausalActivation("softmax"),),
        placement=placement,
        output_activation=False,
        dropout=0,
        limits=LIMITS,
    )
    controls = json.loads(request.construction.controls_json)
    controls["task"] = asdict(task)
    controls["source"] = {
        "topology": "network",
        "task": asdict(task),
        "network_prior": asdict(prior),
        "root": asdict(p.JointRootBase("gaussian", 3)),
    }
    changed = replace(
        request,
        recipe=task,
        construction=replace(request.construction, controls_json=json.dumps(controls)),
    )
    assert fresh_source_request(changed)
    values = generate_requested(changed, 0).inputs
    assert not torch.equal(values, values[:1].expand_as(values))
