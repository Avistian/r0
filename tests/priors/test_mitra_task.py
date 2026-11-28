"""Mitra standalone native tasks, persistent replay and independent source identities."""

import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from sklearn.ensemble import RandomForestClassifier  # pyright: ignore[reportMissingTypeStubs]

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.generation.lib.requests import record_matches


def small(task: str = "classification") -> p.MitraRecipe:
    return p.MitraRecipe(
        p.PopulationTreePlan(
            family="rf", task=task, rows=64, input_width=5, estimators=3, classes=3
        ),
        p.MixedFitPopulation(categorical_fraction=(0.4, 0.4)),
        rows=64,
        context_rows=32,
    )


@pytest.mark.parametrize("kind", ["classification", "regression"])
def test_native_task_and_source_identity(kind: str) -> None:
    recipe = small(kind)
    task = p.generate_task(recipe, seed=8, task_id=2)
    realized = p.recipe_from_dict(json.loads(task.recipe_json)["recipe"])
    assert isinstance(realized, p.RealizedMitraRecipe)
    np.testing.assert_array_equal(
        task.targets.numpy(), np.asarray(realized.population.predictions)[:, 0]
    )
    assert task.target_origin == "native-variable-v1"
    assert task.probabilities is None
    assert task.episode().task_type == recipe.task.task_type
    assert sum(f.kind == "categorical" for f in task.feature_schema) == 2
    alternate_split = p.generate_task(replace(recipe, split=1, context_rows=16), seed=8, task_id=2)
    assert alternate_split.source_task_id == task.source_task_id
    assert alternate_split.episode_id != task.episode_id
    assert torch.equal(alternate_split.targets, task.targets)
    fresh = p.generate_task(recipe, seed=8, task_id=3)
    assert fresh.source_task_id != task.source_task_id
    assert not torch.equal(fresh.inputs, task.inputs)


def test_task_matches_classifier_and_archive_replay_never_refits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recipe = small()
    task = p.generate_task(recipe, seed=8, task_id=2)
    record = json.loads(task.recipe_json)
    realized = p.recipe_from_dict(record["recipe"])
    assert isinstance(realized, p.RealizedMitraRecipe)
    fit = realized.population.fit
    model: Any = RandomForestClassifier(**json.loads(fit.backend_parameters[0]))
    model.fit(np.asarray(fit.inputs), np.asarray(fit.targets)[:, 0])
    np.testing.assert_array_equal(task.targets.numpy(), model.predict(task.inputs.numpy()))
    run = g.RunRequest(recipe, seed=8, count=1, start=2, max_bytes=16000000, max_seconds=60)
    assert record_matches(record, run, 2)

    def forbidden(*args: Any, **kwargs: Any) -> None:
        pytest.fail("replay refitted the classifier")

    monkeypatch.setattr(RandomForestClassifier, "fit", forbidden)
    reopened = p.recipe_from_dict(record["recipe"])
    replay = p.generate_task(reopened, seed=8, task_id=2)
    assert replay.recipe_json == task.recipe_json
    assert torch.equal(replay.inputs, task.inputs)
    assert torch.equal(replay.targets, task.targets)
    archive = tmp_path / "mitra.zip"
    g.save_group(archive, [(2, task)], max_bytes=16000000)
    assert len(list(g.load_group(archive))) == 1
    assert not record_matches(record, replace(run, seed=9), 2)
    with pytest.raises(ValueError, match="identity"):
        p.generate_task(reopened, seed=8, task_id=3)
    record["recipe"]["seed"] = 9
    with pytest.raises(ValueError, match="identity"):
        p.recipe_from_dict(record["recipe"])


def test_run_resume_and_coverage_freshness(tmp_path: Path) -> None:
    request = g.RunRequest(small(), count=2, seed=3, max_bytes=16000000, max_seconds=60)
    first = g.run_generation(request, tmp_path)
    assert first.completed == 2
    assert g.run_generation(request, tmp_path).attempted == 0
    g.CoveragePlan(
        (g.CoverageStratum("mitra", replace(request, count=1)),), total=2, require_fresh=True
    )
    task = p.generate_task(request.recipe, seed=3, task_id=0)
    frozen = p.recipe_from_dict(json.loads(task.recipe_json)["recipe"])
    with pytest.raises(ValueError, match="fresh|independent"):
        g.CoveragePlan(
            (g.CoverageStratum("frozen", replace(request, recipe=frozen, count=1)),),
            total=1,
            require_fresh=True,
        )


def test_request_decode_and_limits() -> None:
    recipe = small()
    assert p.recipe_from_dict(json.loads(json.dumps(asdict(recipe)))) == recipe
    with pytest.raises(ValueError, match="limit"):
        g.RunRequest(
            recipe,
            seed=1,
            count=1,
            max_bytes=16000000,
            max_seconds=60,
            causal_limits=p.CausalLimits(parameters=1000),
        )
    with pytest.raises(ValueError, match="CPU"):
        g.RunRequest(recipe, seed=1, count=1, max_bytes=16000000, max_seconds=60, device="cuda")


def test_combined_forest_and_population_budget_rejects_before_fit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbidden(*args: Any, **kwargs: Any) -> None:
        pytest.fail("combined resident budget was not checked before fitting")

    monkeypatch.setattr(RandomForestClassifier, "fit", forbidden)
    # Each separate forest/table estimate fits 25k; their simultaneous storage does not.
    with pytest.raises(p.GenerationResourceError, match="parameter limit"):
        p.generate_task(
            p.MitraRecipe(
                p.PopulationTreePlan(
                    family="rf",
                    task="classification",
                    rows=128,
                    input_width=5,
                    depth=8,
                    estimators=4,
                    classes=3,
                ),
                rows=128,
                context_rows=64,
                limits=p.CausalLimits(parameters=25000),
            ),
            seed=3,
            task_id=0,
        )
