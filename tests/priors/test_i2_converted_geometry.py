"""Typed proposal continuation preserves frozen mechanisms and exact task custody."""

import copy
import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p


def controls(mode: str = "neighbor_disc", *, parent: bool = False, exhausted: bool = False):
    function = p.JointFunctionPrior(functions="disc", discretization_centers=2)
    proposals = p.I2GraphProposalRequest(
        min_nodes=2,
        max_nodes=2,
        groups=(p.FeatureGroup("x", 1 if exhausted else 2), p.FeatureGroup("y", 1)),
        subsample=False,
        filter_unpredictable_graphs=True,
        offset=-1e100 if exhausted else 1e100,
        proposal_limit=1 if exhausted else 3,
    )
    geometry = p.ConvertedGraphRequest(
        p.CauchyGraphPrior(2, proposals.offset),
        (("a", "b", "c"),) if exhausted else (("a", "b", "c"), ()),
        ("n", "y"),
        rows=16,
        context_rows=8,
        calibration_rows=16,
        subsample=False,
        width_prior=p.JointWidthPrior(1, 2),
        function_prior=function,
        root_prior=p.JointRootPrior(families=("gaussian",), function=function),
        converter_prior=p.CategoricalConverterPrior(
            modes=(mode,),
            function=function,
            embeddings=p.JointRootPrior(families=("gaussian",), function=function),
        ),
        composition=p.ParentCompositionPrior(mode="aggregate", aggregation="sum")
        if parent
        else None,
    )
    return p.I2ConvertedGeometryRequest(proposals, geometry)


def sample(request: p.I2ConvertedGeometryRequest):
    streams = [np.random.default_rng(s) for s in (8, 2, 5, 6)]
    return p.sample_i2_converted_geometry(
        request,
        seed=19,
        task_id=23,
        named_rng=streams[0],
        raw_rng=streams[1],
        calibration_rng=streams[2],
        fit_rng=streams[3],
    )


@pytest.mark.parametrize(
    "mode",
    [
        "neighbor_id",
        "neighbor_disc",
        "neighbor_func",
        "neighbor_int",
        "softmax_id",
        "softmax_disc",
        "softmax_int",
    ],
)
def test_modes_frozen_reopen_without_materializers(mode: str, monkeypatch: pytest.MonkeyPatch):
    recipe = sample(controls(mode))
    assert recipe.graph is not None
    original = p.generate_task(recipe, seed=19, task_id=23)

    def forbidden(*args: object, **kwargs: object):
        raise AssertionError("archive attempted function materialization")

    for module in (
        "converted_graph_materialization",
        "categorical_converter_realization",
        "parent_function_realization",
        "joint_root_realization",
        "joint_function_realization",
    ):
        monkeypatch.setattr(
            f"r0.modules.priors.lib.{module}.materialize_joint_function", forbidden, raising=False
        )
        monkeypatch.setattr(
            f"r0.modules.priors.lib.{module}.materialize_joint_root", forbidden, raising=False
        )
    restored = p.recipe_from_dict(json.loads(json.dumps(asdict(recipe))))
    assert restored == recipe
    repeated = p.generate_task(restored, seed=19, task_id=23)
    assert torch.equal(original.inputs, repeated.inputs)
    assert torch.equal(original.targets, repeated.targets)
    assert original.classes == ("n", "y")
    assert original.feature_schema[0].vocabulary == ("a", "b", "c")
    inspected = p.explain_generation(repeated, [15, 0, 15])
    assert inspected["target_origin"] == "native-variable-v1"
    with pytest.raises(ValueError, match="identity"):
        p.generate_task(restored, seed=19, task_id=24)
    with pytest.raises(ValueError, match="enclosing"):
        recipe.graph.validate_replay()


def test_parent_fit_and_converter_tampering_refuse():
    recipe = sample(controls("neighbor_func", parent=True))
    data = json.loads(json.dumps(asdict(recipe)))
    assert p.recipe_from_dict(data) == recipe
    mutations: list[dict[str, Any]] = []
    changed = copy.deepcopy(data)
    changed["graph"]["converters"][0]["converter"]["representatives"][0][0] += 1
    mutations.append(changed)
    changed = copy.deepcopy(data)
    changed["graph"]["realizations"][0]["calibration"]["values"][0][0] += 1
    mutations.append(changed)
    changed = copy.deepcopy(data)
    changed["graph"]["raw"][0]["values"][0] += 1
    mutations.append(changed)
    changed = copy.deepcopy(data)
    changed["graph"]["calibrations"][0]["raw_stop"] += 1
    mutations.append(changed)
    for changed in mutations:
        with pytest.raises(ValueError, match="differ|disagree|identity|calibration|bound"):
            p.recipe_from_dict(changed)
    task = p.generate_task(recipe, seed=19, task_id=23)
    with pytest.raises(ValueError, match="differ|disagree|inputs"):
        p.explain_generation(replace(task, inputs=task.inputs + 1), [0])


def run_request(request: p.I2ConvertedGeometryRequest):
    construction = g.GraphConstruction(
        json.dumps(
            {
                "topology": "tabicl-i2-geometry",
                "version": "i2-geometry-construction-r0-v1",
                "task": asdict(request.task),
                "request": asdict(request),
                "engine": "PCG64",
            }
        ),
        31,
    )
    return g.RunRequest(
        request.task,
        seed=19,
        count=1,
        max_seconds=60,
        max_bytes=32_000_000,
        construction=construction,
    )


def test_saved_online_identity_and_resume(tmp_path: Path):
    run = run_request(controls("softmax_disc"))
    with g.OnlineDatasetStream(run, workers=1) as stream:
        item = next(stream)
        path = tmp_path / "task.zip"
        g.save_group(path, [(item.task_id, item.task)], max_bytes=32_000_000)
        loaded = next(g.load_group(path))
        assert loaded.recipe_json == item.task.recipe_json
        assert torch.equal(loaded.inputs, item.task.inputs)
        from r0.modules.generation.lib.i2_geometry_construction import i2_record_matches

        assert i2_record_matches(json.loads(loaded.recipe_json), run, item.task_id)
        assert not i2_record_matches(json.loads(loaded.recipe_json), run, item.task_id + 1)
        stream.acknowledge(item.task_id, used_for_training=False)
        assert stream.state_dict()["trained"] == 0
    result = g.run_generation(run, tmp_path / "saved")
    assert result.completed == 1
    assert g.run_generation(run, tmp_path / "saved").attempted == 0


def test_exhausted_typed_envelope_retains_proposals():
    request = controls(exhausted=True)
    # Shared readouts can overlap even on an edgeless graph; choose a fixed explicit
    # proposal seed with disjoint readouts instead of changing the source criterion.
    streams = [np.random.default_rng(s) for s in (8, 2, 5, 6)]
    recipe = p.sample_i2_converted_geometry(
        request,
        seed=19,
        task_id=23,
        named_rng=streams[0],
        raw_rng=streams[1],
        calibration_rng=streams[2],
        fit_rng=streams[3],
    )
    assert recipe.exhausted
    assert recipe.graph is None
    assert p.recipe_from_dict(json.loads(json.dumps(asdict(recipe)))) == recipe
    with pytest.raises(p.I2ProposalExhaustedError):
        p.generate_task(recipe, seed=19, task_id=23)
