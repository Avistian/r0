"""Saved learning curves agree with independently known class probabilities."""

import math
from collections import Counter
from pathlib import Path

import pytest
import torch

from r0.modules.model import LearnerConfig, TinyLearner
from r0.modules.training import controlled_episode, evaluate_episodes, learning_curve_point


def test_learning_curve_groups_binary_probabilities_without_changing_weights() -> None:
    model = TinyLearner(LearnerConfig(), rng=torch.Generator().manual_seed(7))
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
    episodes = tuple(controlled_episode(320032, i, "binary") for i in range(12))
    rows = evaluate_episodes(model, episodes)
    point = learning_curve_point(rows)
    assert point["metrics"]["binary"]["loss"] == pytest.approx(math.log(2))
    expected = Counter(sum(int(y) for y in episode.context_targets) for episode in episodes)
    groups = point["binary_context_counts"]
    assert {group["ones"]: group["episodes"] for group in groups} == dict(expected)
    for group in groups:
        assert group["context_rows"] == 8
        assert group["predicted_probability"] == pytest.approx(0.5)
        assert group["oracle_probability"] == pytest.approx((group["ones"] + 1) / 10)


def test_learning_stage_writes_declared_points_and_scores_only_final_weights(
    tmp_path: Path,
) -> None:
    import json

    from r0.modules.training import Trainer, TrainingConfig, run_learning_stage

    trainer = Trainer(
        TrainingConfig(max_steps=4, learning_rate_schedule="linear-cooldown", tracking="disabled"),
        tmp_path,
    )
    heldout = tuple(controlled_episode(320032, i, "binary") for i in range(4))
    _, final = run_learning_stage(trainer, heldout, measure_every=3)
    files = sorted((tmp_path / "curve").glob("step-*.json"))
    points = [json.loads(path.read_text()) for path in files]
    assert [point["step"] for point in points] == [0, 3, 4]
    assert points[-1]["learning_rate"] == pytest.approx(0.0001)
    assert final == points[-1]["metrics"]
    assert trainer.budget.read()["updates"] == 4
    assert (tmp_path / "initial.json").exists()
    assert (tmp_path / "final.json").exists()
