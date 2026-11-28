"""Typed batch captures survive archive, parallel generation and interruption resume."""

import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.generation.lib.construction import GraphConstruction
from r0.modules.generation.lib.requests import generate_requested, selected_recipe


def campaign(classes: int = 2) -> g.RunRequest:
    functions = p.JointFunctionPrior(
        functions="lin", matrix=p.JointMatrixPrior(families=("gaussian",))
    )
    roots = p.JointRootPrior(families=("gaussian",), function=functions)
    source = p.ConvertedGraphRequest(
        p.AttachmentGraphPrior(nodes=3),
        (("a", "b", "c"), ()),
        tuple(str(i) for i in range(classes)),
        rows=16,
        context_rows=8,
        calibration_rows=16,
        width_prior=p.JointWidthPrior(low=1, high=2),
        function_prior=functions,
        root_prior=roots,
        converter_prior=p.CategoricalConverterPrior(
            modes=("softmax_disc",), function=functions, embeddings=roots
        ),
        pipeline_prior=p.JointPipelinePrior(
            gaussian_noise=True,
            converter=p.JointNumericalConverterPrior(
                allow_kumaraswamy=False, allow_activation=False
            ),
        ),
    )
    return g.RunRequest(
        source.task(),
        seed=31,
        start=9,
        count=2,
        group_size=1,
        max_seconds=30,
        max_bytes=12_000_000,
        construction=GraphConstruction(
            json.dumps({"topology": "actual-typed-batch-graph", "request": asdict(source)}), seed=18
        ),
    )


@pytest.mark.parametrize("classes", [0, 2, 3])
def test_typed_batch_archive_replay_and_capture_targets(classes: int, tmp_path: Path):
    request = campaign(classes)
    recipe = selected_recipe(request, 9)
    assert isinstance(recipe, p.TypedBatchGraphRecipe)
    assert p.recipe_from_dict(json.loads(json.dumps(asdict(recipe)))) == recipe
    task = p.generate_task(recipe, seed=31, task_id=9)
    assert p.validate_typed_batch_task(task) == recipe
    np.testing.assert_array_equal(task.inputs, recipe.batch.inputs)
    np.testing.assert_array_equal(task.targets, recipe.batch.targets)
    assert task.target_origin == "native-variable-v1"
    assert task.feature_schema[0].vocabulary == ("a", "b", "c")
    if classes:
        assert task.targets.dtype == torch.int64
    archive = tmp_path / "batch.zip"
    g.save_group(archive, [(9, task)], max_bytes=12_000_000)
    loaded = next(g.load_group(archive))
    assert loaded.episode() == task.episode()
    p.validate_typed_batch_task(loaded)
    trace = p.explain_generation(loaded, [15, 0, 15])
    assert trace["rows"] == [15, 0, 15]
    nodes = {n["id"]: n for n in trace["nodes"]}
    np.testing.assert_array_equal(nodes["target"]["values"], task.targets[[15, 0, 15], None])
    retained = g.RunRequest(recipe, seed=31, start=9, count=1, max_seconds=30, max_bytes=12_000_000)
    assert g.run_generation(retained, tmp_path / "retained").completed == 1
    assert g.run_generation(retained, tmp_path / "retained").attempted == 0
    with pytest.raises(ValueError, match="count=1"):
        replace(retained, count=2)


@pytest.mark.parametrize("field", ["inputs", "targets", "scores", "probabilities"])
def test_typed_batch_producer_tampering_rejects(field: str, tmp_path: Path):
    request = replace(campaign(), count=1)
    task = generate_requested(request, 9)
    tensor = getattr(task, field).clone()
    tensor.flatten()[0] += 1
    result = g.run_generation(request, tmp_path, produce=lambda _: replace(task, **{field: tensor}))
    assert result.completed == 0
    assert result.failed == 1
    assert not list(tmp_path.rglob("data-*.json"))


def test_typed_batch_parallel_campaign_and_resume(tmp_path: Path):
    request = g.load_request(Path("configs/generation/actual-typed-batch-graph-cpu.json"))
    assert g.request_from_dict(json.loads(json.dumps(asdict(request)))) == request
    first = g.run_guarded(request, tmp_path, workers=2)
    assert first.returncode == 0, first.stderr
    assert first.summary is not None
    assert first.summary["completed"] == 2
    tasks = [
        t for path in tmp_path.rglob("data-*.json") for t in g.load_group(path.with_suffix(".zip"))
    ]
    assert len({t.inputs.numpy().tobytes() for t in tasks}) == 2
    second = g.run_guarded(request, tmp_path, workers=1)
    assert second.returncode == 0, second.stderr
    assert second.summary is not None
    assert second.summary["generated"] == 0


def test_typed_batch_partial_resume_keeps_original_population(tmp_path: Path):
    request = campaign()
    expected = generate_requested(request, 10)

    def stop(task_id: int):
        if task_id == 10:
            raise KeyboardInterrupt("simulated Colab stop")
        return generate_requested(request, task_id)

    with pytest.raises(KeyboardInterrupt):
        g.run_generation(request, tmp_path, produce=stop)
    resumed = g.run_generation(request, tmp_path)
    assert resumed.completed == 2
    assert resumed.attempted == 1
    tasks = [
        t for path in tmp_path.rglob("data-*.json") for t in g.load_group(path.with_suffix(".zip"))
    ]
    actual = next(t for t in tasks if json.loads(t.recipe_json)["task_id"] == 10)
    np.testing.assert_array_equal(actual.inputs, expected.inputs)
    np.testing.assert_array_equal(actual.targets, expected.targets)
