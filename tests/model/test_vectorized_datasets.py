from dataclasses import replace

import pytest
import torch

from r0.modules.episodes import Episode, TaskType
from r0.modules.model import LearnerConfig, TinyLearner
from r0.modules.priors import LinearRecipe, generate_linear
from r0.modules.training import query_loss


@pytest.mark.parametrize("task_type", ["regression", "binary", "multiclass"])
def test_dataset_batch_matches_scalar_predictions_and_gradients(task_type: TaskType) -> None:
    recipe = LinearRecipe(
        rows=16,
        context_rows=8,
        features=2,
        signal_features=2,
        active_features=2,
        task_type=task_type,
        classes=0 if task_type == "regression" else 3 if task_type == "multiclass" else 2,
    )
    episodes: list[Episode] = [
        generate_linear(recipe, seed=i, task_id=i).episode() for i in range(3)
    ]
    model = TinyLearner(LearnerConfig(max_queries=8), rng=torch.Generator().manual_seed(7))
    expected = [model(e.predictor_view()) for e in episodes]
    reference_loss = torch.stack(
        [query_loss(p, e) for p, e in zip(expected, episodes, strict=True)]
    ).mean()
    reference_loss.backward()  # pyright: ignore[reportUnknownMemberType] -- upstream torch stub
    gradients = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none=True)
    actual = model.forward_batch([e.predictor_view() for e in episodes])
    for a, b in zip(actual, expected, strict=True):
        torch.testing.assert_close(a.raw, b.raw, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(a.values, b.values, atol=1e-6, rtol=1e-5)
    loss = torch.stack([query_loss(p, e) for p, e in zip(actual, episodes, strict=True)]).mean()
    loss.backward()  # pyright: ignore[reportUnknownMemberType] -- upstream torch stub
    for name, p in model.named_parameters():
        if name in gradients:
            torch.testing.assert_close(p.grad, gradients[name], atol=1e-6, rtol=1e-4)
    views = [e.predictor_view() for e in episodes]
    changed = (
        replace(views[1], context_targets=tuple(float(i * 100) for i in range(8)))
        if task_type == "regression"
        else replace(
            views[1],
            context_targets=tuple(
                views[1].classes[(views[1].classes.index(str(t)) + 1) % len(views[1].classes)]
                for t in views[1].context_targets
            ),
        )
    )
    again = model.forward_batch([views[0], changed, views[2]])
    torch.testing.assert_close(again[0].raw, actual[0].raw)
    torch.testing.assert_close(again[2].raw, actual[2].raw)
