"""One synthetic training objective for each measured table, before grouping by family."""

from importlib import import_module
from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytestmark = pytest.mark.usefixtures("pretrain_scripts")


def test_same_ten_logits_as_training_even_for_binary() -> None:
    obj = import_module("pretrain.objectives")
    learner = import_module("graph_supply.learner")
    t = SimpleNamespace(support=np.arange(80) % 2, labels=np.array([1, 0]))
    raw = torch.zeros(2, 10)
    measured = obj.measure(t, 2, raw)
    assert measured["loss"] == learner.loss(raw[None], torch.tensor([[1, 0]])).item()
    assert measured["loss"] == pytest.approx(np.log(10))
    assert measured["baseline"] == pytest.approx(np.log(2))


def test_identical_pinball_normalization_and_bound() -> None:
    obj = import_module("pretrain.objectives")
    learner = import_module("graph_supply.learner")
    t = SimpleNamespace(labels=np.array([3, -1200, 1000]), scale=2.0, location=1.0)
    raw = torch.zeros(3, 999)
    result = obj.measure(t, 0, raw)
    expected = learner.loss(raw[None], torch.tensor([[1.0, -32.0, 32.0]])).item()
    assert result["loss"] == expected
    assert result["baseline"] == pytest.approx(65 / 6)
    assert result["bounded"] == 2


def test_reject_invalid_measurement() -> None:
    obj = import_module("pretrain.objectives")
    t = SimpleNamespace(labels=np.arange(5) % 2, support=np.arange(80) % 2)
    for raw in (torch.zeros(5, 2), torch.full((5, 10), torch.nan), torch.zeros(4, 10)):
        with pytest.raises(ValueError, match="calibration prediction"):
            obj.measure(t, 2, raw)
