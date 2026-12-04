"""Typed actual-population I2 custody and retained-fit continuation through public APIs."""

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


def controls(mode: str = "neighbor_disc", *, later: tuple[int, ...] = (), exhausted: bool = False):
    function = p.JointFunctionPrior(functions="disc", discretization_centers=2)
    proposals = p.I2GraphProposalRequest(
        min_nodes=2,
        max_nodes=2,
        groups=(p.FeatureGroup("x", 1 if exhausted else 2), p.FeatureGroup("y", 1)),
        offset=-1e100 if exhausted else 1e100,
        subsample=False,
        filter_unpredictable_graphs=True,
        proposal_limit=1 if exhausted else 3,
    )
    converted = p.ConvertedGraphRequest(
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
        pipeline_prior=p.JointPipelinePrior(gaussian_noise=True),
        composition=p.ParentCompositionPrior(mode="aggregate", aggregation="sum"),
        converter_prior=p.CategoricalConverterPrior(
            modes=(mode,),
            function=function,
            embeddings=p.JointRootPrior(families=("gaussian",), function=function),
        ),
    )
    return p.I2TypedBatchRequest(
        p.I2ConvertedGeometryRequest(proposals, converted), later_rows=later
    )


def sample(request: p.I2TypedBatchRequest):
    streams = [np.random.default_rng(s) for s in (8, 2, 5, 6)]
    recipe = p.sample_i2_typed_batch(
        request,
        seed=19,
        task_id=23,
        named_rng=streams[0],
        raw_rng=streams[1],
        calibration_rng=streams[2],
        fit_rng=streams[3],
    )
    assert tuple(snapshot_generator(r) for r in streams) == recipe.final
    return recipe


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
def test_first_batch_reopens_with_function_materializers_disabled(
    mode: str, monkeypatch: pytest.MonkeyPatch
):
    recipe = sample(controls(mode))
    assert recipe.first is not None
    task = p.generate_task(recipe, seed=19, task_id=23)

    def forbidden(*args: object, **kwargs: object):
        raise AssertionError("first population archive refitted a function")

    for module in (
        "typed_batch_materialization",
        "categorical_converter_realization",
        "parent_function_realization",
        "joint_function_realization",
        "joint_root_realization",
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
    assert torch.equal(repeated.inputs, task.inputs)
    assert torch.equal(repeated.targets, task.targets)
    assert task.classes == ("n", "y")
    assert task.feature_schema[0].vocabulary == ("a", "b", "c")
    assert p.explain_generation(task, [15, 0, 15])["target_max_error"] == 0
    with pytest.raises(ValueError, match="identity"):
        p.generate_task(recipe, seed=19, task_id=24)
    with pytest.raises(ValueError, match="enclosing"):
        recipe.first.validate_replay()


def test_later_populations_preserve_fits_and_reject_mutations():
    recipe = sample(controls("softmax_disc", later=(24, 32)))
    assert recipe.first is not None
    assert recipe.continuation is not None
    task = p.generate_task(recipe, seed=19, task_id=23)
    assert task.inputs.shape == (32, 2)
    assert p.recipe_from_dict(asdict(recipe)) == recipe
    assert p.explain_generation(task, [31, 0, 31])["target_max_error"] == 0
    for node, draw in zip(recipe.first.nodes, recipe.continuation.latest.nodes, strict=True):
        if not isinstance(node.mechanism, p.JointRootRealization):
            assert draw.root is None
    data = json.loads(json.dumps(asdict(recipe)))
    changed = copy.deepcopy(data)
    changed["continuation"]["passes"][-1]["categories"][0]["probabilities"][0][0] += 0.1
    with pytest.raises(ValueError, match="differ"):
        p.recipe_from_dict(changed)
    changed = copy.deepcopy(data)
    changed["first"]["categories"][0]["fitted"]["calibration"]["sample"][0][0] += 1
    with pytest.raises(ValueError, match="differ"):
        p.recipe_from_dict(changed)
    with pytest.raises(ValueError, match="differ"):
        p.explain_generation(replace(task, targets=1 - task.targets), [0])


def run_request(request: p.I2TypedBatchRequest, *, start: int = 0):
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
        start=start,
        max_seconds=60,
        max_bytes=32_000_000,
        construction=construction,
    )


def test_saved_online_request_identity_and_resume(tmp_path: Path):
    run = run_request(controls("neighbor_func", later=(24,)))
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
    assert g.run_generation(run, tmp_path / "saved").completed == 1
    assert g.run_generation(run, tmp_path / "saved").attempted == 0


def test_exhausted_sidecar_retains_typed_scope(tmp_path: Path):
    request = controls(exhausted=True)
    exhausted = sample(request)
    assert exhausted.exhausted
    assert exhausted.first is None
    assert p.recipe_from_dict(asdict(exhausted)) == exhausted
    with pytest.raises(p.I2ProposalExhaustedError):
        p.generate_task(exhausted, seed=19, task_id=23)
    run = run_request(request, start=1)
    assert g.run_generation(run, tmp_path).failed == 1
    log = next(tmp_path.rglob("failures-*.jsonl"))
    from r0.modules.generation.lib.failure_evidence import verify_failure_evidence

    decoded = verify_failure_evidence(json.loads(log.read_text()), log, run)
    assert isinstance(decoded, p.SampledI2TypedBatch)
    assert decoded.exhausted
    assert g.run_generation(run, tmp_path).attempted == 0
