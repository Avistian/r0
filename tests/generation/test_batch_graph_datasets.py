"""Retained actual-batch graph populations generate one resumable dataset identity."""

import json
import zipfile
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.episodes import TaskType
from r0.modules.generation.lib.requests import request_from_dict
from r0.modules.priors.lib.generator_snapshot import GeneratorSnapshot


def recipe(task_type: str = "regression") -> p.BatchGraphRecipe:
    classes = {"regression": 0, "binary": 2, "multiclass": 3}[task_type]
    width = 3 if task_type == "multiclass" else 1
    functions = p.JointFunctionPrior(
        functions="lin", matrix=p.JointMatrixPrior(families=("gaussian",))
    )
    request = p.JointGraphRequest(
        p.LinearRecipe(
            rows=16,
            context_rows=8,
            features=1,
            active_features=1,
            signal_features=1,
            task_type=cast(TaskType, task_type),
            classes=classes,
        ),
        ((), (0,)),
        (2, width),
        ((0, 0),),
        tuple((1, j) for j in range(width)),
        calibration_rows=16,
        root_prior=p.JointRootPrior(families=("gaussian",), function=functions),
        function_prior=functions,
    )
    batch = p.sample_batch_graph_pass(
        request,
        pipeline_prior=p.JointPipelinePrior(
            gaussian_noise=True,
            converter=p.JointNumericalConverterPrior(
                allow_kumaraswamy=False, allow_activation=False
            ),
        ),
        named_rng=np.random.default_rng(114),
        raw_rng=np.random.default_rng(115),
        calibration_rng=np.random.default_rng(116),
        fit_rng=np.random.default_rng(117),
    )
    return p.BatchGraphRecipe(batch, seed=31, task_id=9)


@pytest.mark.parametrize("task_type", ["regression", "binary", "multiclass"])
def test_batch_dataset_generation_archive_and_original_row_trace(
    task_type: str, tmp_path: Path
) -> None:
    source = recipe(task_type)
    task = p.generate_task(source, seed=31, task_id=9)
    np.testing.assert_array_equal(task.inputs, source.batch.inputs)
    np.testing.assert_array_equal(task.scores, source.batch.scores)
    assert p.recipe_from_dict(json.loads(json.dumps(asdict(source)))) == source
    assert p.validate_batch_graph_task(task) == source
    archive = tmp_path / "batch.zip"
    g.save_group(archive, [(9, task)], max_bytes=8_000_000)
    loaded = next(g.load_group(archive))
    assert loaded.episode() == task.episode()
    assert p.validate_batch_graph_task(loaded) == source
    trace = p.explain_generation(loaded, [15, 0, 15])
    assert trace["rows"] == [15, 0, 15]
    nodes = {node["id"]: node for node in trace["nodes"]}
    np.testing.assert_array_equal(
        nodes["batch-0-state"]["values"], np.asarray(source.batch.nodes[0].state)[[15, 0, 15]]
    )
    np.testing.assert_array_equal(nodes["observed"]["values"], task.inputs[[15, 0, 15]])


def test_batch_run_saves_once_and_resumes_without_new_dataset(tmp_path: Path) -> None:
    source = recipe()
    request = g.RunRequest(source, seed=31, start=9, count=1, max_seconds=30, max_bytes=8_000_000)
    result = g.run_generation(request, tmp_path)
    assert result.completed == 1, result
    resumed = g.run_generation(request, tmp_path)
    assert resumed.completed == 1
    assert resumed.attempted == 0
    assert len(list(tmp_path.rglob("data-*.zip"))) == 1


@pytest.mark.parametrize("changes", [{"seed": 32}, {"start": 10}, {"count": 2}, {"device": "cuda"}])
def test_retained_batch_identity_rejects_relabeling(changes: dict[str, Any]) -> None:
    values: dict[str, Any] = {
        "seed": 31,
        "start": 9,
        "count": 1,
        "max_seconds": 30,
        "max_bytes": 8_000_000,
        **changes,
    }
    with pytest.raises(ValueError, match="exact seed/task identity"):
        g.RunRequest(recipe(), **values)


def test_batch_outer_identity_rejects_before_source_restore(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = recipe()
    data = asdict(
        g.RunRequest(source, seed=31, start=9, count=1, max_seconds=30, max_bytes=8_000_000)
    )
    data["count"] = 2

    def forbidden(*args: object, **kwargs: object):
        raise AssertionError("identity must be admitted before source RNG restoration")

    monkeypatch.setattr(GeneratorSnapshot, "restore", forbidden)
    with pytest.raises(ValueError, match="count=1"):
        request_from_dict(data)


def test_batch_task_semantics_reject_changed_predictors_and_targets() -> None:
    task = p.generate_task(recipe(), seed=31, task_id=9)
    for field in ("inputs", "scores", "targets"):
        changed = getattr(task, field).clone()
        changed.flatten()[0] += 1
        with pytest.raises(ValueError, match="semantics|differ"):
            p.validate_batch_graph_task(replace(task, **{field: changed}))
    assert torch.isfinite(task.inputs).all()


@pytest.mark.parametrize("field", ["inputs", "scores", "targets"])
def test_batch_producer_rejects_corruption_before_archive(tmp_path: Path, field: str) -> None:
    source = recipe()
    task = p.generate_task(source, seed=31, task_id=9)
    changed = getattr(task, field).clone()
    changed.flatten()[0] += 1
    supplied = replace(task, **{field: changed})
    request = g.RunRequest(source, seed=31, start=9, count=1, max_seconds=30, max_bytes=8_000_000)
    decoded = request_from_dict(json.loads(json.dumps(asdict(request))))
    assert decoded == request
    result = g.run_generation(decoded, tmp_path, produce=lambda _: supplied)
    assert result.failed == 1
    assert result.completed == 0
    archives = list(tmp_path.rglob("data-*.zip"))
    for archive in archives:
        assert not archive.with_suffix(".json").exists()
        with zipfile.ZipFile(archive) as stored:
            assert stored.namelist() == []
        with pytest.raises(ValueError, match="no completion receipt"):
            list(g.load_group(archive))
    failures = [
        json.loads(line)
        for path in tmp_path.rglob("failures-*.jsonl")
        for line in path.read_text().splitlines()
    ]
    assert len(failures) == 1
    assert failures[0]["stage"] == "producer-validation"
