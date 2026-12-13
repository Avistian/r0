"""The graph admission policy is explicit and replayed from the saved prior."""

import json

import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p


def _request(profile: str, mib: int, rows: int = 4096) -> g.RunRequest:
    entry = g.production_family_components(profile=profile)["graph/lin"]
    return g.dataset_family_request(
        task=p.LinearRecipe(),
        shape=p.TabICLShapeOptions(
            min_features=8,
            max_features=8,
            max_seq_len=rows,
            min_train_size=0.5,
            max_train_size=0.5,
        ),
        mechanism=entry["mechanism"],
        seed=173,
        count=1,
        causal_limits=p.CausalLimits(**{**entry["causal_limits"], "working_bytes": mib * 2**20}),
    )


def test_calibrated_graph_recovers_exact_draw_under_unchanged_budget() -> None:
    with pytest.raises(ValueError, match="aggregate graph construction"):
        g.generate_requested_task(_request("original", 256), 0)
    reference = g.generate_requested_task(_request("original", 8192), 0).task
    request = _request("calibrated-graph-v1", 256)
    generated = g.generate_requested_task(request, 0)
    assert generated.training_eligible
    task = generated.task
    assert torch.equal(task.inputs, reference.inputs)
    assert torch.equal(task.targets, reference.targets)
    recipe = json.loads(task.recipe_json)["recipe"]
    assert recipe["graph"]["admission"]["version"] == "joint-graph-admission-v2"
    assert recipe["graph"]["admission"]["planned_working_bytes"] < 256 * 2**20
    p.recipe_from_dict(recipe, limits=request.causal_limits)
    recipe["graph"]["admission"]["version"] = "joint-graph-admission-v1"
    with pytest.raises(ValueError, match="replay"):
        p.recipe_from_dict(recipe, limits=request.causal_limits)


def test_calibrated_profile_keeps_limits_and_retains_refusals() -> None:
    original = g.production_family_components()
    calibrated = g.production_family_components(profile="calibrated-graph-v1")
    assert original.keys() == calibrated.keys()
    for family, entry in calibrated.items():
        assert entry["causal_limits"] == original[family]["causal_limits"]
        assert entry["production_profile"] == "calibrated-graph-v1"
        mechanism = entry["mechanism"]
        if (
            family.startswith("graph/")
            and not family.startswith("graph/parents-")
            and family not in ("graph/source-i2", "graph/pipeline")
        ):
            assert mechanism["construction"]["controls"]["source"].pop("version") == (
                "geometry-graph-calibrated-v1"
            )
        assert mechanism == original[family]["mechanism"]
    with pytest.raises(ValueError, match="aggregate graph construction"):
        g.generate_requested_task(_request("calibrated-graph-v1", 256, rows=20_000), 0)
