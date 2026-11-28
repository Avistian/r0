"""Frequency classification is bound to source population, identities and archive replay."""

import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.generation.lib.requests import selected_recipe


def recipe(population: str = "support", classes: int = 3) -> p.ClassFrequencyRecipe:
    task = p.LinearRecipe(rows=16, context_rows=8, features=2, signal_features=2, active_features=2)
    return p.ClassFrequencyRecipe(task, p.ClassFrequencyPrior((0.5,) * classes), population)


@pytest.mark.parametrize("population", ["support", "population"])
@pytest.mark.parametrize("classes", [2, 3])
def test_generation_calibration_archive_trace(
    population: str, classes: int, tmp_path: Path
) -> None:
    request = recipe(population, classes)
    base = p.generate_task(request.base, seed=31, task_id=9)
    task = p.generate_task(request, seed=31, task_id=9)
    card = json.loads(task.mechanism_json)
    indices = base.context_indices if population == "support" else torch.arange(16)
    assert card["fit_indices"] == [int(v) for v in indices]
    assert card["frequency_fit"]["calibration"] == [float(v) for v in base.targets[indices]]
    assert card["regression_targets"] == [float(v) for v in base.targets]
    np.testing.assert_array_equal(task.inputs, base.inputs)
    assert task.source_task_id != base.source_task_id
    assert task.classes == tuple(f"class-{i}" for i in range(classes))
    assert task.targets.dtype == torch.int64
    assert p.validate_class_frequency_task(task) == request
    assert p.recipe_from_dict(json.loads(json.dumps(asdict(request)))) == request
    path = tmp_path / "frequency.zip"
    g.save_group(path, [(9, task)], max_bytes=8_000_000)
    restored = next(g.load_group(path))
    assert restored.episode() == task.episode()
    p.validate_class_frequency_task(restored)
    trace = p.explain_generation(restored, [15, 0, 15])
    assert trace["family"] == "class-frequency"
    nodes = {n["id"]: n for n in trace["nodes"]}
    np.testing.assert_array_equal(
        nodes["regression-target"]["values"], base.targets[[15, 0, 15], None]
    )
    changed = replace(task, targets=(task.targets + 1) % classes)
    with pytest.raises(ValueError, match="semantic replay"):
        p.validate_class_frequency_task(changed)


def test_guarded_run_resume_and_corrupted_producer(tmp_path: Path) -> None:
    request = g.RunRequest(
        recipe(), seed=31, count=2, group_size=1, max_seconds=60, max_bytes=8_000_000
    )
    first = g.run_guarded(request, tmp_path / "saved", workers=2)
    assert first.returncode == 0, first.stderr
    tasks = [t for path in (tmp_path / "saved").rglob("data-*.zip") for t in g.load_group(path)]
    assert len({t.source_task_id for t in tasks}) == 2
    resumed = g.run_guarded(request, tmp_path / "saved")
    assert resumed.returncode == 0, resumed.stderr
    assert resumed.summary is not None
    assert resumed.summary["generated"] == 0
    task = p.generate_task(request.recipe, seed=31, task_id=0)
    bad = replace(task, targets=(task.targets + 1) % 3)
    result = g.run_generation(replace(request, count=1), tmp_path / "bad", produce=lambda _: bad)
    assert result.failed == 1
    assert result.completed == 0


def test_wrapped_retained_population_keeps_identity_and_count_guard() -> None:
    original = g.load_request(Path("configs/generation/actual-batch-graph-cpu.json"))
    base = selected_recipe(original, original.start)
    wrapped = p.ClassFrequencyRecipe(base, p.ClassFrequencyPrior((1.0, 1.0)))
    request = g.RunRequest(
        wrapped,
        seed=original.seed,
        start=original.start,
        count=1,
        max_seconds=60,
        max_bytes=12_000_000,
    )
    with pytest.raises(ValueError, match="count=1"):
        replace(request, count=2)
    assert (
        p.generate_task(wrapped, seed=original.seed, task_id=original.start).task_type == "binary"
    )
    raw = asdict(request)
    raw["count"] = 2
    with pytest.raises(ValueError, match="count=1"):
        g.request_from_dict(raw)


def test_classification_source_and_nested_wrapper_rejected() -> None:
    with pytest.raises(ValueError, match="regression source"):
        p.ClassFrequencyRecipe(
            p.LinearRecipe(task_type="binary", classes=2), p.ClassFrequencyPrior((1.0, 1.0))
        )
    with pytest.raises(ValueError, match="regression source"):
        p.ClassFrequencyRecipe(recipe(), p.ClassFrequencyPrior((1.0, 1.0)))


def test_interrupted_adapter_run_resumes_same_source_ids(tmp_path: Path) -> None:
    request = g.RunRequest(
        recipe(), seed=31, count=2, group_size=1, max_seconds=60, max_bytes=8_000_000
    )

    def interrupted(task_id: int) -> p.TrainingTask:
        if task_id == 1:
            raise KeyboardInterrupt("interrupted runtime")
        return p.generate_task(request.recipe, seed=request.seed, task_id=task_id)

    with pytest.raises(KeyboardInterrupt):
        g.run_generation(request, tmp_path, produce=interrupted)
    resumed = g.run_generation(request, tmp_path)
    assert resumed.completed == 2
    assert resumed.attempted == 1
    tasks = [
        t
        for receipt in tmp_path.rglob("data-*.json")
        for t in g.load_group(receipt.with_suffix(".zip"))
    ]
    expected = p.generate_task(request.recipe, seed=31, task_id=1)
    assert expected.source_task_id in {t.source_task_id for t in tasks}


def test_typed_regression_source_preserves_native_features() -> None:
    request = g.load_request(Path("configs/generation/actual-typed-batch-graph-cpu.json"))
    assert request.construction is not None
    controls = json.loads(request.construction.controls_json)
    controls["request"]["target_vocabulary"] = []
    source_request = replace(
        request,
        recipe=p.LinearRecipe(
            rows=16, context_rows=8, features=2, active_features=2, signal_features=2
        ),
        construction=replace(request.construction, controls_json=json.dumps(controls)),
    )
    source_recipe = selected_recipe(source_request, request.start)
    source = p.generate_task(source_recipe, seed=request.seed, task_id=request.start)
    wrapped = p.ClassFrequencyRecipe(source_recipe, p.ClassFrequencyPrior((0.5, 2.0, 1.0)))
    result = p.generate_task(wrapped, seed=request.seed, task_id=request.start)
    assert result.feature_schema == source.feature_schema
    torch.testing.assert_close(result.inputs, source.inputs, rtol=0, atol=0)
    assert result.target_origin == "adapter-v1"
    p.validate_class_frequency_task(result)
