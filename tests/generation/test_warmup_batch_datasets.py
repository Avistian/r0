"""Warm-up is discarded without changing independent-source identity or resume safety."""

import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.generation.lib.requests import generate_requested, selected_recipe
from r0.modules.priors.lib.generator_snapshot import GeneratorSnapshot


def campaign(typed: bool, ensure_iid: bool = True) -> g.RunRequest:
    name = "actual-typed-batch-graph-cpu.json" if typed else "actual-batch-graph-cpu.json"
    if ensure_iid:
        name = "warmup-typed-batch-graph-cpu.json" if typed else "warmup-batch-graph-cpu.json"
    request = g.load_request(Path("configs/generation") / name)
    assert request.construction is not None
    fields = json.loads(request.construction.controls_json)
    fields["ensure_iid"] = ensure_iid
    return replace(
        request,
        count=2,
        construction=replace(request.construction, controls_json=json.dumps(fields)),
    )


@pytest.mark.parametrize("typed", [False, True])
def test_warmup_dataset_source_identity_archive_and_trace(typed: bool, tmp_path: Path):
    request = campaign(typed)
    base = selected_recipe(campaign(typed, False), 9)
    recipe = selected_recipe(request, 9)
    assert isinstance(recipe, p.WarmupBatchRecipe)
    assert p.recipe_from_dict(json.loads(json.dumps(asdict(recipe)))) == recipe
    task = p.generate_task(recipe, seed=31, task_id=9)
    original = p.generate_task(base, seed=31, task_id=9)
    assert task.source_task_id == original.source_task_id
    assert task.episode_id != original.episode_id
    np.testing.assert_array_equal(task.inputs, recipe.continuation.inputs)
    assert not np.array_equal(task.inputs, original.inputs)
    np.testing.assert_array_equal(task.scores, recipe.continuation.scores)
    if typed:
        np.testing.assert_array_equal(task.targets, recipe.continuation.targets)
        assert task.target_origin == "native-variable-v1"
        assert task.feature_schema == original.feature_schema
    assert json.loads(task.mechanism_json)["independent_source_count"] == 1
    p.validate_warmup_batch_task(task)
    archive = tmp_path / "warmup.zip"
    g.save_group(archive, [(9, task)], max_bytes=12_000_000)
    loaded = next(g.load_group(archive))
    assert loaded.episode() == task.episode()
    p.validate_warmup_batch_task(loaded)
    trace = p.explain_generation(loaded, [15, 0, 15])
    assert trace["warmup_passes"] == trace["emitted_pass"] == 1
    nodes = {n["id"]: n for n in trace["nodes"]}
    np.testing.assert_array_equal(nodes["observed"]["values"], task.inputs[[15, 0, 15]])
    retained = g.RunRequest(recipe, seed=31, start=9, count=1, max_seconds=30, max_bytes=12_000_000)
    with pytest.raises(ValueError, match="count=1"):
        replace(retained, count=2)


@pytest.mark.parametrize("typed", [False, True])
def test_warmup_parallel_campaign_and_resume(typed: bool, tmp_path: Path):
    request = campaign(typed)
    assert g.request_from_dict(json.loads(json.dumps(asdict(request)))) == request
    first = g.run_guarded(request, tmp_path, workers=2)
    assert first.returncode == 0, first.stderr
    assert first.summary is not None
    assert first.summary["completed"] == 2
    tasks = [
        t
        for receipt in tmp_path.rglob("data-*.json")
        for t in g.load_group(receipt.with_suffix(".zip"))
    ]
    assert len({t.source_task_id for t in tasks}) == 2
    resumed = g.run_guarded(request, tmp_path, workers=1)
    assert resumed.returncode == 0, resumed.stderr
    assert resumed.summary is not None
    assert resumed.summary["generated"] == 0


def test_warmup_partial_resume_and_producer_rejection(tmp_path: Path):
    request = campaign(True)
    expected = generate_requested(request, 10)

    def stop(task_id: int):
        if task_id == 10:
            raise KeyboardInterrupt("runtime stopped")
        return generate_requested(request, task_id)

    with pytest.raises(KeyboardInterrupt):
        g.run_generation(request, tmp_path / "resume", produce=stop)
    result = g.run_generation(request, tmp_path / "resume")
    assert result.completed == 2
    assert result.attempted == 1
    saved = [
        t
        for receipt in (tmp_path / "resume").rglob("data-*.json")
        for t in g.load_group(receipt.with_suffix(".zip"))
    ]
    actual = next(t for t in saved if json.loads(t.recipe_json)["task_id"] == 10)
    np.testing.assert_array_equal(actual.inputs, expected.inputs)
    task = generate_requested(request, 9)
    changed = task.inputs.clone()
    changed[0, 1] += 1
    rejected = g.run_generation(
        replace(request, count=1),
        tmp_path / "reject",
        produce=lambda _: replace(task, inputs=changed),
    )
    assert rejected.failed == 1
    assert rejected.completed == 0


def test_warmup_outer_identity_rejected_before_restoring_rng(monkeypatch: pytest.MonkeyPatch):
    recipe = selected_recipe(campaign(False), 9)
    data = asdict(
        g.RunRequest(recipe, seed=31, start=9, count=1, max_seconds=30, max_bytes=12_000_000)
    )
    data["count"] = 2

    def forbidden(*args: object, **kwargs: object):
        raise AssertionError("outer identity must reject before replay")

    monkeypatch.setattr(GeneratorSnapshot, "restore", forbidden)
    with pytest.raises(ValueError, match="count=1"):
        g.request_from_dict(data)
