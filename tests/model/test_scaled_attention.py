from dataclasses import replace

import pytest
import torch

from r0.modules.episodes import Episode, Feature, Row, TaskType
from r0.modules.model import LearnerConfig, TinyLearner
from r0.modules.priors import LinearRecipe, generate_linear
from r0.modules.training import query_loss


@pytest.mark.parametrize("task_type", ["regression", "binary", "multiclass"])
@pytest.mark.parametrize("typed", [False, True])
def test_scaled_attention_matches_reference_predictions_and_gradients(
    task_type: TaskType, typed: bool
) -> None:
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
    if typed:

        def typed_rows(rows: tuple[Row, ...]) -> tuple[Row, ...]:
            return tuple(
                Row(
                    row.id,
                    (None if i == 1 else row.values[0], None if i == 2 else f"category-{i % 3}"),
                )
                for i, row in enumerate(rows)
            )

        episodes = [
            replace(
                e,
                features=(Feature("value", "continuous"), Feature("category", "categorical")),
                context=typed_rows(e.context),
                queries=typed_rows(e.queries),
            )
            for e in episodes
        ]
    model = TinyLearner(LearnerConfig(max_queries=8), rng=torch.Generator().manual_seed(7))
    expected = [model(e.predictor_view()) for e in episodes]
    reference_loss = torch.stack(
        [query_loss(p, e) for p, e in zip(expected, episodes, strict=True)]
    ).mean()
    reference_loss.backward()  # pyright: ignore[reportUnknownMemberType] -- upstream torch stub
    gradients = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none=True)
    scaled = TinyLearner(
        replace(model.config, execution_profile="a100-v1", attention_chunk_tokens=8),
        rng=torch.Generator().manual_seed(7),
    )
    actual = scaled.forward_batch([e.predictor_view() for e in episodes])
    for a, b in zip(actual, expected, strict=True):
        torch.testing.assert_close(a.raw, b.raw, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(a.values, b.values, atol=1e-6, rtol=1e-5)
    loss = torch.stack([query_loss(p, e) for p, e in zip(actual, episodes, strict=True)]).mean()
    loss.backward()  # pyright: ignore[reportUnknownMemberType] -- upstream torch stub
    for name, p in scaled.named_parameters():
        if name in gradients:
            torch.testing.assert_close(p.grad, gradients[name], atol=1e-6, rtol=1e-4)


@pytest.mark.parametrize(
    ("scale", "width", "blocks"),
    [("pilot", 32, 2), ("small", 64, 12), ("medium", 128, 12), ("target", 128, 24)],
)
def test_a100_profiles_declare_model_scale_without_claiming_hardware_fit(
    scale: str, width: int, blocks: int
) -> None:
    config = LearnerConfig.a100(scale=scale)
    assert (config.cell_width, config.icl_blocks) == (width, blocks)
    assert config.max_context + config.max_queries == 60_000
    assert config.max_features == 256
    model = TinyLearner(config, rng=torch.Generator().manual_seed(7))
    count = sum(p.numel() for p in model.parameters())
    if scale == "target":
        assert 45_000_000 < count < 60_000_000


def test_small_a100_can_opt_in_to_512_features() -> None:
    default = LearnerConfig.a100(scale="small")
    wide = LearnerConfig.a100(scale="small", max_features=512)
    assert default == LearnerConfig.a100(scale="small", max_features=256)
    assert wide == replace(default, max_features=512)
    for config, expected in ((default, 7_030_775), (wide, 7_047_159)):
        learner = TinyLearner(config, rng=torch.Generator().manual_seed(7))
        assert sum(p.numel() for p in learner.parameters()) == expected


def test_a100_opt_in_preserves_profile_ceiling_checks() -> None:
    with pytest.raises(ValueError, match="max_features exceeds declared allocation ceiling 512"):
        LearnerConfig.a100(max_features=513)
    assert LearnerConfig(max_features=128).max_features == 128
    with pytest.raises(ValueError, match="max_features exceeds declared allocation ceiling 128"):
        LearnerConfig(max_features=129)
