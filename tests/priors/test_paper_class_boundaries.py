"""Literal P1 target intervals, absent classes and public lifecycle."""

import json
from dataclasses import asdict, replace
from pathlib import Path

import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p


def recipe(scope: str = "population", classes: int = 4):
    return p.PaperClassBoundaryRecipe(
        p.LinearRecipe(rows=16, features=2, signal_features=2, active_features=2, context_rows=8),
        classes=classes,
        replacement=True,
        fit_scope=scope,
    )


@pytest.mark.parametrize("scope", ["population", "context"])
@pytest.mark.parametrize("classes", [2, 4])
def test_literal_boundaries_and_whole_declared_label_permutation(scope: str, classes: int):
    result = p.generate_task(recipe(scope, classes), seed=9, task_id=1)
    card = json.loads(result.mechanism_json)
    fit = card["fit"]
    y = card["continuous_targets"]
    assert fit["boundaries"] == [y[i] for i in fit["sampled_rows"]]
    expected = [fit["permutation"][sum(b < v for b in fit["boundaries"])] for v in y]
    assert result.targets.numpy().tolist() == expected
    assert sorted(fit["permutation"]) == list(range(classes))
    assert result.probabilities is None
    if scope == "context":
        assert set(fit["sampled_rows"]) <= set(result.context_indices.numpy().tolist())
    replay = p.generate_task(p.recipe_from_dict(asdict(recipe(scope, classes))), seed=9, task_id=1)
    assert torch.equal(result.targets, replay.targets)


def test_population_split_invariance_and_absent_classes_preserved():
    first = p.generate_task(recipe(classes=100), seed=3, task_id=1)
    second = p.generate_task(
        replace(recipe(classes=100), base=replace(recipe().base, split=3)), seed=3, task_id=1
    )
    assert torch.equal(first.targets, second.targets)
    assert len(first.classes) == 100
    assert len(set(first.targets.numpy().tolist())) < 100
    assert first.source_task_id == second.source_task_id
    assert first.episode_id != second.episode_id


def test_saved_online_and_resume(tmp_path: Path):
    run = g.RunRequest(
        recipe(), seed=13, count=2, group_size=2, max_seconds=120, max_bytes=16_000_000
    )
    assert g.request_from_dict(asdict(run)) == run
    report = g.run_generation(run, tmp_path)
    assert (report.completed, report.failed) == (2, 0)
    with g.OnlineDatasetStream(run) as stream:
        for task in g.load_group(next(tmp_path.rglob("data-*.zip"))):
            p.explain_generation(task, [0])
            online = next(stream)
            assert task.recipe_json == online.task.recipe_json
            assert torch.equal(task.targets, online.task.targets)
            stream.acknowledge(online.task_id, used_for_training=False)
    assert g.run_generation(run, tmp_path).attempted == 0


def test_inspection_rejects_changed_labels():
    task = p.generate_task(recipe(), seed=9, task_id=1)
    assert p.explain_generation(task, [0, 3])["kind"] == "p1-class-boundaries"
    with pytest.raises(ValueError, match="semantic replay"):
        p.explain_generation(replace(task, targets=(task.targets + 1) % 4), [0])


def test_inspection_rejects_forged_target_type():
    task = p.generate_task(recipe(), seed=9, task_id=1)
    with pytest.raises(ValueError, match="semantic replay"):
        p.explain_generation(replace(task, task_type="regression"), [0])
