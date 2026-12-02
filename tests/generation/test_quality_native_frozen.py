"""Frozen learned native families keep raw custody and saved/online identities."""

import copy
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.generation.lib.requests import generate_requested, record_matches


def source(family: str, parent: bool = False):
    outer = g.request_from_dict(
        json.loads(Path("configs/generation/quality-dynamic-native.json").read_text())
    )
    assert outer.construction is not None
    controls = json.loads(outer.construction.controls_json)
    request = controls["source"]
    construction = json.loads(request["construction"]["controls_json"])
    function = asdict(
        p.JointFunctionPrior(functions=family, frequencies=4, discretization_centers=2)
    )
    construction["function_prior"] = function
    construction["root_prior"]["function"] = function
    construction["calibration_rows"] = 32
    if parent:
        construction["parents"] = ((), (), (0, 1))
        construction["domains"] = (
            construction["domains"][0],
            construction["domains"][0],
            construction["domains"][1],
        )
        construction["observed"] = ((0, 0), (1, 0))
        construction["target"] = (2, 0)
        request.pop("recipe", None)
        construction["composition"] = asdict(
            p.ParentCompositionPrior(source="extension", mode="aggregate", aggregation="weighted")
        )
        construction["version"] = "native-parent-graph-request-v1"
    request["construction"]["controls_json"] = json.dumps(construction)
    return g.request_from_dict(request)


@pytest.mark.parametrize(
    ("family", "parent"),
    [(f, False) for f in ("disc", "tree", "em", "mlp", "prod")] + [("disc", True)],
)
def test_frozen_native_catalog_without_fit(
    family: str, parent: bool, monkeypatch: pytest.MonkeyPatch
):
    from r0.modules.priors.lib import native_graph_sampling

    request = source(family, parent)
    assert request.construction is not None
    graph = request.construction.build(p.CausalLimits(), episode_seed=request.seed, task_id=0)
    assert isinstance(graph, p.SampledNativeGraph)
    original = p.generate_task(graph, seed=202, task_id=0)

    def fail(*args: object, **kwargs: object) -> Any:
        raise AssertionError("frozen native replay invoked a learned materializer")

    monkeypatch.setattr(native_graph_sampling, "materialize_joint_root", fail)
    monkeypatch.setattr(native_graph_sampling, "materialize_joint_function", fail)
    frozen = p.generate_frozen_native(graph, seed=202, task_id=0)
    assert frozen.recipe_json == original.recipe_json
    assert torch.equal(frozen.inputs, original.inputs)
    assert torch.equal(frozen.targets, original.targets)
    restored = p.native_graph_from_dict_frozen(asdict(graph))
    assert restored == graph
    bad = copy.deepcopy(asdict(graph))
    bad["recipe"]["observed"] = ((1, 0),)
    with pytest.raises(ValueError, match="construction differs"):
        p.native_graph_from_dict_frozen(bad)


def test_learned_native_quality_saved_online_and_frozen_match(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from r0.modules.priors.lib import native_graph_sampling, tabicl_filter_backend

    request = g.source_quality_request(
        source("disc"), p.SourceQualityPolicy("a1", max_attempts=1), retry_seed=73
    )
    task = generate_requested(request, 0)

    def fail(*args: object, **kwargs: object) -> Any:
        raise AssertionError("archive matching refit native functions or OOB forest")

    with monkeypatch.context() as patch:
        patch.setattr(native_graph_sampling, "materialize_joint_root", fail)
        patch.setattr(native_graph_sampling, "materialize_joint_function", fail)
        patch.setattr(tabicl_filter_backend, "fit_filter_forest", fail)
        assert record_matches(json.loads(task.recipe_json), request, 0)
    result = g.run_generation(request, tmp_path)
    assert result.completed == 1
    assert result.failed == 0
    saved = next(g.load_group(next(tmp_path.rglob("*.zip"))))
    with g.OnlineDatasetStream(request, workers=1) as stream:
        item = next(stream)
        assert item.task.recipe_json == saved.recipe_json
        assert torch.equal(item.task.inputs, saved.inputs)
        stream.acknowledge(item.task_id, used_for_training=False)
        assert stream.state_dict()["trained"] == 0
    assert g.run_generation(request, tmp_path).attempted == 0


def test_nested_categorical_quality_refuses_before_generation():
    quality = g.source_quality_request(source("disc"), p.SourceQualityPolicy("a1", max_attempts=1))
    with pytest.raises(ValueError, match="outer failure-custody binding"):
        g.categorical_source_request(
            (("quality", 1, quality),), seed=1, count=1, require_fresh=False
        )
