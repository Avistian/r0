from dataclasses import replace
from pathlib import Path

import pytest
import torch

from r0.modules.episodes import Feature, PredictorView, Row
from r0.modules.model import LearnerConfig, TinyLearner


def example() -> PredictorView:
    return PredictorView(
        "multiclass",
        (Feature("x", "continuous"),),
        (Row("c0", (0.0,)), Row("c1", (2.0,))),
        ("a", "c"),
        (Row("q0", (1.0,)), Row("q1", (3.0,))),
        ("a", "b", "c"),
        "declared",
    )


def test_declared_absent_class_and_query_isolation() -> None:
    model = TinyLearner(LearnerConfig(), rng=torch.Generator().manual_seed(31)).eval()
    view = example()
    prediction = model.forward(view)
    assert prediction.classes == ("a", "b", "c")
    assert prediction.values.shape == (2, 3)
    assert bool((prediction.values > 0).all())
    torch.testing.assert_close(prediction.values.sum(-1), torch.ones(2))
    alone = model.forward(replace(view, queries=view.queries[:1]))
    hostile = model.forward(replace(view, queries=(view.queries[0], Row("other", (1e30,)))))
    torch.testing.assert_close(alone.values[0], prediction.values[0])
    torch.testing.assert_close(hostile.values[0], prediction.values[0])
    reordered = replace(
        view, context=view.context[::-1], context_targets=view.context_targets[::-1]
    )
    torch.testing.assert_close(model.forward(reordered).values, prediction.values)


def test_forward_requires_inference_view() -> None:
    model = TinyLearner(LearnerConfig(), rng=torch.Generator().manual_seed(31))
    with pytest.raises(TypeError, match="PredictorView"):
        model.forward(object())  # type: ignore[arg-type]


def test_save_reload_preserves_outputs_and_explicit_rng(tmp_path: "Path") -> None:
    from r0.modules.model import load_learner, save_learner

    before = torch.random.get_rng_state().clone()
    model = TinyLearner(LearnerConfig(), rng=torch.Generator().manual_seed(7)).eval()
    torch.testing.assert_close(torch.random.get_rng_state(), before)
    expected = model.forward(example()).values
    save_learner(model, tmp_path / "model")
    loaded = load_learner(tmp_path / "model")
    torch.testing.assert_close(loaded.forward(example()).values, expected, rtol=0, atol=0)
    torch.testing.assert_close(torch.random.get_rng_state(), before)
