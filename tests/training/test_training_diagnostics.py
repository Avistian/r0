"""Independent reference numbers at the public diagnostics boundary."""

import math

import pytest
import torch

from r0.modules.model import LearnerConfig, TinyLearner
from r0.modules.training import controlled_episode, evaluate_episodes


def test_uniform_logits_match_known_binary_cross_entropy() -> None:
    model = TinyLearner(LearnerConfig(), rng=torch.Generator().manual_seed(3))
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
    episode = controlled_episode(42, 0, "binary")
    rows = evaluate_episodes(model, (episode,))
    assert rows[0]["loss"] == pytest.approx(math.log(2), abs=1e-6)
    assert rows[0]["prior_loss"] == pytest.approx(math.log(2), abs=1e-6)
    assert rows[0]["shuffled_loss"] == rows[0]["loss"]
    assert rows[0]["query_ids"] == [row.id for row in episode.queries]
