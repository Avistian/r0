"""I2 shared proposal continuation with independently frozen numerical pipelines."""

import copy
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p


def controls(*, family: str = "lin", exhausted: bool = False, innovation: bool = False):
    proposals = p.I2GraphProposalRequest(
        min_nodes=2,
        max_nodes=2,
        groups=(p.FeatureGroup("x", 1), p.FeatureGroup("y", 1)),
        subsample=False,
        offset=-1e100 if exhausted else 1e100,
        filter_unpredictable_graphs=True,
        proposal_limit=1 if exhausted else 3,
    )
    function = p.JointFunctionPrior(functions=family)
    pipeline = (
        p.JointInnovationPipelinePrior()
        if innovation
        else p.JointPipelinePrior(gaussian_noise=True)
    )
    geometry = p.GeometryPipelineRequest(
        p.CauchyGraphPrior(2, proposals.offset),
        p.LinearRecipe(rows=16, context_rows=8, features=1, signal_features=1, active_features=1),
        subsample=False,
        width_prior=p.JointWidthPrior(1, 2),
        calibration_rows=4,
        root_prior=p.JointRootPrior(families=("gaussian",), function=function),
        function_prior=function,
        pipeline_prior=pipeline,
    )
    return p.I2PipelineGeometryRequest(proposals, geometry)


def sample(request: p.I2PipelineGeometryRequest):
    rngs = [np.random.default_rng(s) for s in (8, 2, 5, 6)]
    result = p.sample_i2_geometry(
        request, named_rng=rngs[0], raw_rng=rngs[1], calibration_rng=rngs[2], fit_rng=rngs[3]
    )

    assert isinstance(result, p.SampledI2PipelineGeometry)
    return result


@pytest.mark.parametrize("family", ["lin", "tree", "gp"])
def test_frozen_roundtrip_no_function_refit(family: str, monkeypatch: pytest.MonkeyPatch):
    recipe = sample(controls(family=family))
    before = p.generate_task(recipe, seed=19, task_id=23)
    import r0.modules.priors.lib.geometry_graph_sampling as geometry
    import r0.modules.priors.lib.joint_graph_materialization as materialization

    def forbidden(*args: object, **kwargs: object):
        raise AssertionError("frozen function must not be fitted again")

    monkeypatch.setattr(geometry, "materialize_joint_graph", forbidden)
    monkeypatch.setattr(materialization, "materialize_joint_function", forbidden)
    monkeypatch.setattr(materialization, "materialize_joint_root", forbidden)
    restored = p.recipe_from_dict(json.loads(json.dumps(asdict(recipe))))
    assert isinstance(restored, p.SampledI2PipelineGeometry)
    assert restored.graph is not None
    after = p.generate_task(restored, seed=19, task_id=23)
    assert restored == recipe
    assert before.recipe_json == after.recipe_json
    assert torch.equal(before.inputs, after.inputs)
    assert torch.equal(before.targets, after.targets)
    assert (
        restored.graph.registry.operations[: len(restored.proposals.registry.operations)]
        == restored.proposals.registry.operations
    )


def test_pipeline_calibration_numeric_oracle_and_tamper():
    recipe = sample(controls())
    for fitted in recipe.pipelines:
        raw = np.asarray(fitted.calibration.sample)
        stage = fitted.pipeline.stages[0]
        assert isinstance(stage, p.CalibratedStandardization)
        # Independent population mean/std convention, additive epsilon1e-4.
        np.testing.assert_allclose(stage.mean, raw.mean(axis=0), rtol=0, atol=1e-14)
        np.testing.assert_allclose(stage.inverse_std, 1 / (raw.std(axis=0) + 1e-4), rtol=1e-12)
    data = json.loads(json.dumps(asdict(recipe)))
    for mutation in ("sample", "range", "runtime", "version"):
        changed = copy.deepcopy(data)
        if mutation == "sample":
            changed["pipelines"][0]["calibration"]["sample"][0][0] += 1
        elif mutation == "range":
            changed["pipelines"][0]["raw_start"] += 1
        elif mutation == "runtime":
            changed["graph"]["runtime"]["nodes"][0]["pipeline"]["node_importance"] += 1
        else:
            changed["version"] = "sampled-i2-proposed-geometry-v1"
        with pytest.raises(ValueError, match="differs|fields|interval"):
            p.recipe_from_dict(changed)


def test_extended_innovation_and_exhaustion():
    recipe = sample(controls(innovation=True))
    assert p.recipe_from_dict(json.loads(json.dumps(asdict(recipe)))) == recipe
    exhausted = sample(controls(exhausted=True))
    assert exhausted.exhausted
    assert exhausted.pipelines == ()
    assert exhausted.final[2:] == exhausted.initial[2:]
    assert p.recipe_from_dict(json.loads(json.dumps(asdict(exhausted)))) == exhausted
    with pytest.raises(ValueError, match="exhausted"):
        p.generate_task(exhausted, seed=1, task_id=2)


def test_saved_online_identity_and_wrong_task_refusal(tmp_path: Path):
    request = controls()
    construction = g.GraphConstruction(
        json.dumps(
            {
                "topology": "tabicl-i2-geometry",
                "version": "i2-geometry-construction-r0-v1",
                "task": asdict(request.geometry.task),
                "request": asdict(request),
                "engine": "PCG64",
            }
        ),
        31,
    )
    run = g.RunRequest(
        request.geometry.task,
        seed=19,
        count=1,
        max_seconds=60,
        max_bytes=32_000_000,
        construction=construction,
    )
    with g.OnlineDatasetStream(run, workers=1) as stream:
        item = next(stream)
        path = tmp_path / "task.zip"
        g.save_group(path, [(item.task_id, item.task)], max_bytes=32_000_000)
        saved = next(g.load_group(path))
        assert saved.recipe_json == item.task.recipe_json
        assert torch.equal(saved.inputs, item.task.inputs)
        assert torch.equal(saved.targets, item.task.targets)
        from r0.modules.generation.lib.i2_geometry_construction import i2_record_matches

        record = json.loads(saved.recipe_json)
        assert i2_record_matches(record, run, item.task_id)
        assert not i2_record_matches(record, run, item.task_id + 1)
        stream.acknowledge(item.task_id, used_for_training=False)
        assert stream.state_dict()["trained"] == 0
