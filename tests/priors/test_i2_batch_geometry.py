"""I2 accepted proposals feed actual rows, retaining identity and child fits."""

import copy
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.priors.lib.generator_snapshot import snapshot_generator


def controls(*, family: str = "lin", later: bool = False, exhausted: bool = False):
    proposals = p.I2GraphProposalRequest(
        min_nodes=2,
        max_nodes=2,
        groups=(p.FeatureGroup("x", 1), p.FeatureGroup("y", 1)),
        subsample=False,
        offset=-1e100 if exhausted else 1e100,
        filter_unpredictable_graphs=True,
        proposal_limit=1 if exhausted else 3,
    )
    function = p.JointFunctionPrior(functions=family, discretization_centers=2)
    task = p.LinearRecipe(rows=16, context_rows=8, features=1, signal_features=1, active_features=1)
    geometry = p.GeometryParentRequest(
        p.CauchyGraphPrior(2, proposals.offset),
        task,
        subsample=False,
        width_prior=p.JointWidthPrior(1, 2),
        calibration_rows=16,
        root_prior=p.JointRootPrior(families=("gaussian",), function=function),
        function_prior=function,
        pipeline_prior=p.JointPipelinePrior(gaussian_noise=True),
        composition=p.ParentCompositionPrior(mode="aggregate", aggregation="sum"),
    )
    return p.I2BatchGeometryRequest(
        p.I2ParentGeometryRequest(proposals, geometry), later_rows=(24,) if later else ()
    )


def sample(request: p.I2BatchGeometryRequest):
    rngs = [np.random.default_rng(s) for s in (8, 2, 5, 6)]
    result = p.sample_i2_batch_geometry(
        request,
        seed=19,
        task_id=23,
        named_rng=rngs[0],
        raw_rng=rngs[1],
        calibration_rng=rngs[2],
        fit_rng=rngs[3],
    )

    assert tuple(snapshot_generator(r) for r in rngs) == result.final
    return result


@pytest.mark.parametrize("family", ["lin", "disc", "gp"])
def test_first_batch_frozen_refit_refusal_and_actual_fit_inputs(
    family: str, monkeypatch: pytest.MonkeyPatch
):
    recipe = sample(controls(family=family))
    assert recipe.first is not None
    import r0.modules.priors.lib.batch_graph_materialization as materialization

    def forbidden(*args: object, **kwargs: object):
        raise AssertionError("first population must not refit")

    monkeypatch.setattr(materialization, "materialize_joint_root", forbidden)
    monkeypatch.setattr(materialization, "materialize_parent_function", forbidden)
    monkeypatch.setattr(materialization, "materialize_joint_function", forbidden)
    restored = p.recipe_from_dict(json.loads(json.dumps(asdict(recipe))))
    assert restored == recipe
    expected = p.generate_task(recipe, seed=19, task_id=23)
    actual = p.generate_task(restored, seed=19, task_id=23)
    assert torch.equal(actual.inputs, expected.inputs)
    assert torch.equal(actual.targets, expected.targets)
    assert actual.inputs.shape == (16, 1)
    with pytest.raises(ValueError, match="identity"):
        p.generate_task(recipe, seed=19, task_id=24)
    with pytest.raises(ValueError, match="enclosing"):
        recipe.first.validate_replay()


def test_later_population_retains_child_fits_and_inspection():
    recipe = sample(controls(family="disc", later=True))
    assert recipe.first is not None
    assert recipe.continuation is not None
    assert recipe.continuation.first is recipe.first
    task = p.generate_task(recipe, seed=19, task_id=23)
    assert task.inputs.shape == (24, 1)
    decoded = p.recipe_from_dict(json.loads(json.dumps(asdict(recipe))))
    assert decoded == recipe
    inspected = p.explain_generation(task, [23, 0, 23])
    assert inspected["signal_max_error"] == 0
    assert inspected["target_max_error"] == 0
    with pytest.raises(ValueError, match="differ"):
        p.explain_generation(replace(task, inputs=task.inputs + 1), [0])


def test_actual_population_and_raw_tamper_refuse():
    recipe = sample(controls(family="disc"))
    data = json.loads(json.dumps(asdict(recipe)))
    for key in ("state", "readout"):
        changed = copy.deepcopy(data)
        changed["first"]["nodes"][0][key][0][0] += 1
        with pytest.raises(ValueError, match="differ"):
            p.recipe_from_dict(changed)
    changed = copy.deepcopy(data)
    changed["first"]["raw"][0]["values"][0] += 1
    with pytest.raises(ValueError, match="differ"):
        p.recipe_from_dict(changed)
    changed = copy.deepcopy(data)
    changed["seed"] = 20
    forged = p.recipe_from_dict(changed)
    with pytest.raises(ValueError, match="identity"):
        p.generate_task(forged, seed=19, task_id=23)


def test_saved_online_request_identity_and_exhaustion(tmp_path: Path):
    request = controls(later=True)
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
    run = g.RunRequest(
        request.task,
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
        from r0.modules.generation.lib.i2_geometry_construction import i2_record_matches

        assert i2_record_matches(json.loads(saved.recipe_json), run, item.task_id)
        assert not i2_record_matches(json.loads(saved.recipe_json), run, item.task_id + 1)
        stream.acknowledge(item.task_id, used_for_training=False)
        assert stream.state_dict()["trained"] == 0
    exhausted = sample(controls(exhausted=True))
    assert exhausted.exhausted
    assert exhausted.first is None
    assert p.recipe_from_dict(json.loads(json.dumps(asdict(exhausted)))) == exhausted
    with pytest.raises(p.I2ProposalExhaustedError, match="exhausted"):
        p.generate_task(exhausted, seed=19, task_id=23)


def test_exhausted_offline_sidecar_and_resume(tmp_path: Path):
    request = controls(exhausted=True)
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
    run = g.RunRequest(
        request.task,
        seed=19,
        count=1,
        start=1,
        max_seconds=60,
        max_bytes=32_000_000,
        construction=construction,
    )
    result = g.run_generation(run, tmp_path)
    assert result.failed == 1
    assert result.completed == 0
    log = next(tmp_path.rglob("failures-*.jsonl"))
    from r0.modules.generation.lib.failure_evidence import verify_failure_evidence

    recipe = verify_failure_evidence(json.loads(log.read_text()), log, run)
    assert isinstance(recipe, p.SampledI2BatchGeometry)
    assert recipe.exhausted
    before = {f.relative_to(tmp_path): f.read_bytes() for f in tmp_path.rglob("*") if f.is_file()}
    resumed = g.run_generation(run, tmp_path)
    assert resumed.attempted == 0
    assert before == {
        f.relative_to(tmp_path): f.read_bytes() for f in tmp_path.rglob("*") if f.is_file()
    }
