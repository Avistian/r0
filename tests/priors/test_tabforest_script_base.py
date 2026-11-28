"""The source script's larger fitting population survives frozen archive replay."""

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from sklearn.tree import DecisionTreeRegressor  # pyright: ignore[reportMissingTypeStubs]

from r0.modules import generation as g
from r0.modules import priors as p


def test_script_base_predictions_and_archive_without_refitting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    request = p.TabForestRecipe(
        rows=64,
        context_rows=32,
        min_features=5,
        max_features=5,
        min_depth=25,
        max_depth=25,
        base_size=10000,
        categorical_x=False,
    )
    task = p.generate_task(request, seed=19, task_id=3)
    realized = p.recipe_from_dict(json.loads(task.recipe_json)["recipe"])
    assert isinstance(realized, p.RealizedTabForestRecipe)
    fit = realized.fit
    assert len(fit.inputs) == len(fit.targets) == 10000
    assert len(fit.function.outputs[0].trees[0].features) > 2047
    oracle: Any = DecisionTreeRegressor(**json.loads(fit.backend_parameters[0]))
    oracle.fit(np.asarray(fit.inputs), np.asarray(fit.targets)[:, 0])
    np.testing.assert_array_equal(task.scores.numpy()[:, 0], oracle.predict(task.inputs.numpy()))

    def forbidden(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("frozen replay must not refit")

    monkeypatch.setattr(DecisionTreeRegressor, "fit", forbidden)
    reopened = p.recipe_from_dict(json.loads(task.recipe_json)["recipe"])
    replay = p.generate_task(reopened, seed=19, task_id=3)
    assert torch.equal(replay.scores, task.scores)
    assert torch.equal(replay.targets, task.targets)
    archive = tmp_path / "script-base.zip"
    g.save_group(archive, [(3, task)], max_bytes=64_000_000)
    loaded = list(g.load_group(archive))
    assert len(loaded) == 1
    assert g.task_content_signature(loaded[0]) == g.task_content_signature(task)
    with pytest.raises(ValueError, match="geometry"):
        replace(fit, plan=replace(fit.plan, rows=1024))


def test_larger_base_is_profile_specific_and_resource_bounded() -> None:
    with pytest.raises(ValueError, match="bounded exploration"):
        p.FittedTreePlan(rows=10000)
    with pytest.raises(ValueError, match="request bounds"):
        p.TabForestRecipe(base_size=10001)
    with pytest.raises(p.GenerationResourceError):
        p.TabForestRecipe(base_size=10000, limits=p.CausalLimits(parameters=100))
