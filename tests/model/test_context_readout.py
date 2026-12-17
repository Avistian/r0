"""A label reversal must reverse predictions even when both label priors are equal."""

from dataclasses import replace

import pytest
import torch

from r0.modules.episodes import Feature, PredictorView, Row
from r0.modules.model import LearnerConfig, TinyLearner


@pytest.mark.parametrize("regression", [False, True])
def test_context_readout(regression: bool) -> None:
    config = replace(
        LearnerConfig.a100(scale="small", max_features=512), execution_profile="a100-context-v2"
    )
    learner = TinyLearner(config, rng=torch.Generator().manual_seed(36701)).eval()
    view = PredictorView(
        "regression" if regression else "binary",
        (Feature("x", "continuous"),),
        tuple(Row(str(i), (x,)) for i, x in enumerate((-1.1, -0.9, 0.9, 1.1))),
        (-1.0, -1.0, 1.0, 1.0) if regression else ("a", "a", "b", "b"),
        (Row("left", (-1.0,)), Row("right", (1.0,))),
        () if regression else ("a", "b"),
        None if regression else "synthetic",
    )
    flipped = replace(view, context_targets=view.context_targets[::-1])
    direct, reverse = learner.forward_batch([view, flipped])
    # Context mean/frequency has zero spread. Check both directions and magnitude.
    for prediction, expected in ((direct, view), (reverse, flipped)):
        target = torch.tensor([-1.0, 1.0] if regression else [0.0, 1.0])
        if expected is flipped:
            target = target.flip(0)
        error = prediction.values[:, -1] - target
        assert float(error.detach().square().mean()) < (0.25 if regression else 0.1)
        torch.testing.assert_close(
            prediction.values, learner.forward(expected).values, atol=1e-5, rtol=1e-5
        )
        torch.testing.assert_close(
            prediction.raw, learner.inspect(expected).prediction.raw, atol=1e-5, rtol=1e-5
        )
        single = learner.forward(replace(expected, queries=expected.queries[:1]))
        torch.testing.assert_close(prediction.values[:1], single.values, atol=1e-5, rtol=1e-5)
    loss = direct.raw.square().mean() + reverse.raw.square().mean()
    loss.backward()  # pyright: ignore[reportUnknownMemberType] -- upstream torch stub
    grad = dict(learner.named_parameters())["icl.0.v.weight"].grad
    assert grad is not None
    assert torch.isfinite(grad).all()
    assert grad.abs().sum() > 0
