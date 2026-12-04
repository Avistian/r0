"""Known prediction problems assessed through the public context-only interface."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.priors import TrainingTask


def linear_task() -> TrainingTask:
    x = torch.linspace(-2, 2, 256, dtype=torch.float64).reshape(-1, 1)
    y = 3 * x[:, 0] + 2
    return TrainingTask(
        "literal-linear",
        "episode",
        "regression",
        "{}",
        "{}",
        x,
        y,
        y,
        None,
        torch.arange(224),
        torch.arange(224, 256),
        (),
    )


def test_linear_problem_is_learnable_from_context_and_retains_curve_evidence():
    report = g.probe_learning_curve(
        linear_task(), g.LearningCurveProtocol(train_sizes=(8, 32, 128), validation_rows=64)
    )
    assert report["status"] == "available"
    assert report["summary"]["128"]["linear"]["mean_loss"] < 0.001
    assert report["summary"]["128"]["constant"]["mean_loss"] > 0.2
    assert report["downstream_benefit"] == "NOT_MEASURED"
    for repeat in range(3):
        folds = [f for f in report["folds"] if f["repeat"] == repeat]
        assert [f["train_size"] for f in folds] == [8, 32, 128]
        assert folds[0]["fit_rows"] == folds[2]["fit_rows"][:8]
        assert folds[0]["holdout_rows"] == folds[2]["holdout_rows"]
        assert not set(folds[2]["fit_rows"]) & set(folds[2]["holdout_rows"])
        assert set(folds[2]["fit_rows"] + folds[2]["holdout_rows"]) <= set(range(224))


def test_curve_uses_one_holdout_loss_scale_and_retains_predictions_in_original_units():
    task = linear_task()
    report = g.probe_learning_curve(task)
    folds = [f for f in report["folds"] if f["repeat"] == 0]
    assert all(f["scoring_scale"] == folds[0]["scoring_scale"] for f in folds)
    last = folds[-1]
    expected = task.targets[last["holdout_rows"]]
    assert torch.max(torch.abs(torch.tensor(last["predictions"]["linear"]) - expected)) < 0.1


def test_xor_is_learnable_by_nonlinear_probe_despite_linear_failure():
    x = torch.tensor([[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]]).repeat(64, 1)
    y = (x[:, 0] * x[:, 1] > 0).long()
    task = replace(linear_task(), inputs=x, targets=y, task_type="binary", classes=("no", "yes"))
    report = g.probe_learning_curve(
        task, g.LearningCurveProtocol(train_sizes=(8, 128), validation_rows=64)
    )
    assert report["status"] == "available"
    assert report["summary"]["128"]["forest"]["mean_loss"] == 0
    assert report["summary"]["128"]["linear"]["mean_loss"] > 0.3
    assert report["summary"]["128"]["forest"]["mean_balanced_error"] == 0


def test_query_and_privileged_truth_cannot_change_report_and_rng_is_untouched():
    task = linear_task()
    before = torch.random.get_rng_state()
    report = g.probe_learning_curve(task)
    inputs, targets = task.inputs.clone(), task.targets.clone()
    inputs[task.query_indices] = float("inf")
    targets[task.query_indices] = float("nan")
    poisoned = replace(
        task,
        inputs=inputs,
        targets=targets,
        scores=torch.full_like(targets, float("nan")),
        probabilities=torch.tensor([[float("inf")]]),
        mechanism_json="unreadable truth",
        recipe_json="unreadable metadata",
        source_task_id="different identity",
    )
    assert g.probe_learning_curve(poisoned) == report
    assert torch.equal(before, torch.random.get_rng_state())
    json.dumps(report, allow_nan=False)


def test_insufficient_context_is_explicit_and_never_resizes_training_sizes():
    task = replace(linear_task(), context_indices=torch.arange(48))
    report = g.probe_learning_curve(task)
    assert report["status"] == "partial"
    assert report["unavailable_train_sizes"] == [32, 64]
    assert set(report["summary"]) == {"8", "16"}
    assert g.probe_learning_curve(replace(task, context_indices=torch.arange(3)))["reason"] == (
        "insufficient_context"
    )


def test_random_labels_are_not_claimed_to_demonstrate_learnability():
    rng = torch.Generator().manual_seed(941)
    x = torch.randn((256, 4), generator=rng, dtype=torch.float64)
    y = torch.randint(0, 2, (256,), generator=rng)
    task = replace(linear_task(), inputs=x, targets=y, task_type="binary", classes=("a", "b"))
    report = g.probe_learning_curve(
        task, g.LearningCurveProtocol(train_sizes=(8, 128), validation_rows=64)
    )
    assert report["summary"]["128"]["forest"]["mean_loss"] > 0.35
    assert report["selection_applied"] is False
    assert report["downstream_benefit"] == "NOT_MEASURED"


def test_class_coverage_exposes_majority_only_success():
    task = replace(
        linear_task(),
        targets=torch.zeros(256, dtype=torch.int64),
        task_type="multiclass",
        classes=("a", "b", "c"),
    )
    report = g.probe_learning_curve(task)
    for fold in report["folds"]:
        assert fold["class_coverage"]["absent_from_holdout"] == [1, 2]
        assert fold["class_coverage"]["single_class_fit"] is True
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize(
    "indices",
    [
        torch.tensor([0.0, 1.0, 2.0]),
        torch.tensor([1, 1, 2]),
        torch.tensor([-1, 1, 2]),
        torch.tensor([999, 1, 2]),
    ],
)
def test_invalid_context_indices_are_not_coerced(indices: torch.Tensor):
    assert g.probe_learning_curve(replace(linear_task(), context_indices=indices))["reason"] == (
        "invalid_context_indices"
    )


def test_protocol_caps_work_before_any_fits():
    with pytest.raises(ValueError, match="bounded"):
        g.LearningCurveProtocol(train_sizes=(8, 1024))
    with pytest.raises(ValueError, match="bounded"):
        g.LearningCurveProtocol(repeats=999)
    with pytest.raises(ValueError, match="bounded"):
        g.LearningCurveProtocol(forest_trees=10000)


def test_query_rows_cannot_be_smuggled_into_context_by_overlapping_indices():
    task = replace(linear_task(), query_indices=torch.tensor([0, 225]))
    assert g.probe_learning_curve(task)["reason"] == "overlapping_context_query"


def test_unused_context_label_cannot_break_an_unrelated_folds_fit():
    task = replace(
        linear_task(),
        targets=torch.zeros(256, dtype=torch.float64),
        context_indices=torch.arange(24),
    )
    protocol = g.LearningCurveProtocol(
        train_sizes=(8,), validation_rows=8, repeats=1, max_rows=24, forest_trees=2
    )
    original = g.probe_learning_curve(task, protocol)
    fold = original["folds"][0]
    unused = sorted(set(range(24)) - set(fold["fit_rows"]) - set(fold["holdout_rows"]))[0]
    targets = task.targets.clone()
    targets[unused] = 1e308
    assert g.probe_learning_curve(replace(task, targets=targets), protocol) == original


def test_saved_and_online_tasks_have_identical_diagnostics_and_resume_identity(tmp_path: Path):
    request = g.RunRequest(
        p.LinearRecipe(rows=96, context_rows=80, features=2, signal_features=2, active_features=2),
        seed=17,
        count=1,
        max_seconds=30,
        max_bytes=1_000_000,
    )
    protocol = g.LearningCurveProtocol(train_sizes=(8, 32), validation_rows=16, repeats=1)
    with g.OnlineDatasetStream(request, workers=1) as stream:
        item = next(stream)
        online = g.probe_learning_curve(item.task, protocol)
        state = g.OnlineStreamState.from_dict(stream.state_dict())
        g.save_group(tmp_path / "tasks.zip", [(item.task_id, item.task)], max_bytes=1_000_000)
    saved = next(g.load_group(tmp_path / "tasks.zip"))
    assert g.probe_learning_curve(saved, protocol) == online
    with g.OnlineDatasetStream(request, workers=1, state=state) as resumed:
        replayed = next(resumed)
        assert replayed.task.source_task_id == saved.source_task_id
        assert g.probe_learning_curve(replayed.task, protocol) == online
        resumed.acknowledge(replayed.task_id, used_for_training=False)
        assert resumed.state_dict()["trained"] == 0
