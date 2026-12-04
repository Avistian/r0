"""Explorer diagnostics retain the actual public context-probe semantics."""

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.explorer import ExplorerSession
from r0.modules.explorer.lib.difficulty_view import inspect_difficulty_view


@pytest.mark.parametrize("classification", [False, True])
def test_diagnostics_match_public_probe_and_ignore_query_values(classification: bool) -> None:
    recipe = p.LinearRecipe(
        rows=64,
        context_rows=40,
        task_type="binary" if classification else "regression",
        classes=2 if classification else 0,
    )
    task = p.generate_task(recipe, seed=3, task_id=4)
    view = inspect_difficulty_view(task)
    curve_probe = getattr(g, "probe_learning_curve", None)
    curve_protocol = getattr(g, "LearningCurveProtocol", None)
    curve = callable(curve_probe) and callable(curve_protocol)
    probe: Any
    if callable(curve_probe) and callable(curve_protocol):
        probe = curve_probe(task, curve_protocol(**view["protocol"]))
    else:
        probe = g.probe_context(task, g.SyntheticProbeProtocol())
    assert view["status"] == "available"
    assert view["probe"] == probe
    if not curve:
        assert view["fit_count"] == 20
        assert view["holdout_count"] == 20
    for learner in view["learners"]:
        if curve:
            summary = probe["summary"][str(learner["fit_count"])]
            assert learner["loss"] == summary[learner["learner"]]["mean_loss"]
            baseline = summary["constant"]["mean_loss"]
            assert learner["available_repeats"] == 2
        else:
            losses = probe["losses"][learner["learner"]]
            assert learner["loss"] == sum(losses) / len(losses)
            baseline = view["learners"][0]["loss"]
        assert learner["improvement_over_constant"] == baseline - learner["loss"]
    inputs, targets = task.inputs.clone(), task.targets.clone()
    inputs[task.query_indices] = 1000
    targets[task.query_indices] = 0
    assert inspect_difficulty_view(replace(task, inputs=inputs, targets=targets)) == view
    assert view["seed"] == (0 if curve else None)
    assert view["learning_curve"]["available"] is curve
    assert "NOT_MEASURED" in view["meaning"]
    json.dumps(view, allow_nan=False)


def test_wide_task_reports_public_protocol_limit_without_silent_projection() -> None:
    task = p.generate_task(p.LinearRecipe(features=33), seed=3, task_id=4)
    view = inspect_difficulty_view(task)
    assert view["status"] == "unavailable"
    assert view["reason"] in ("context_too_small_or_feature_limit", "feature_limit")
    assert view["learners"] == []


def test_large_context_is_bounded_by_public_default() -> None:
    task = p.generate_task(p.LinearRecipe(rows=300, context_rows=260), seed=3, task_id=4)
    view = inspect_difficulty_view(task)
    assert view["status"] == "available"
    assert len(view["probe"]["context_rows"]) == view["protocol"]["max_rows"]


def test_small_context_reports_unavailable_sizes_on_learning_curve_backend() -> None:
    task = p.generate_task(p.LinearRecipe(rows=16, context_rows=8), seed=3, task_id=4)
    view = inspect_difficulty_view(task)
    if view["capability"] == "context_learning_curve":
        assert view["status"] == "unavailable"
        assert view["reason"] == "insufficient_context"
        assert view["probe"]["unavailable_train_sizes"] == [4, 8, 16, 32]
        assert view["learners"] == []
    else:
        assert view["learning_curve"]["available"] is False


def test_session_diagnostics_are_read_only_and_bound_to_active_episode(tmp_path: Path) -> None:
    session = ExplorerSession(tmp_path)
    with pytest.raises(ValueError, match="generate or open"):
        session.request("difficulty_view", {})
    generated = session.request(
        "generate",
        {"recipe": {"rows": 64, "context_rows": 40}, "seed": 3, "task_id": 4},
    )
    episode = generated["view"]["episode_id"]
    result = session.request("difficulty_view", {"expected_episode_id": episode})
    assert result["difficulty_view"]["episode_id"] == episode
    assert result["difficulty_view"]["status"] == "available"
    assert session.request("view", {})["view"] == generated["view"]
    with pytest.raises(ValueError, match="active dataset changed"):
        session.request("difficulty_view", {"expected_episode_id": "stale-episode"})
