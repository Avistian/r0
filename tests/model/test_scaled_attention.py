from dataclasses import replace

import pytest
import torch

from r0.modules.episodes import Episode, Feature, Row, TaskType
from r0.modules.model import LearnerConfig, TinyLearner, pack_input
from r0.modules.priors import LinearRecipe, generate_linear
from r0.modules.training import query_loss


@pytest.mark.parametrize(
    ("task_type", "seed"), [("regression", 0), ("regression", 48), ("binary", 0), ("multiclass", 0)]
)
@pytest.mark.parametrize("typed", [False, True])
def test_scaled_attention_matches_reference_predictions_and_gradients(
    task_type: TaskType, typed: bool, seed: int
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
        generate_linear(recipe, seed=seed + i, task_id=i).episode() for i in range(3)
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
    for episode in episodes:
        view = episode.predictor_view()
        ref = pack_input(view, model.config, torch.device("cpu"))
        batched = pack_input(view, scaled.config, torch.device("cpu"))
        assert torch.equal(ref.numeric, batched.numeric)
        assert torch.equal(ref.targets, batched.targets)
        assert (ref.location, ref.scale) == (batched.location, batched.scale)
    actual = scaled.forward_batch([e.predictor_view() for e in episodes])
    # All heads accumulate FP32 roundoff across attention reductions.
    # Near zero, allow 16 eps at unit scale while retaining the relative bound.
    atol = 16 * torch.finfo(torch.float32).eps
    value_atol = atol if task_type == "regression" else 1e-6
    for a, b in zip(actual, expected, strict=True):
        torch.testing.assert_close(a.raw, b.raw, atol=atol, rtol=1e-5)
        torch.testing.assert_close(a.values, b.values, atol=value_atol, rtol=1e-5)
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


def test_receiver_checkpointing_preserves_batched_predictions_and_gradients() -> None:
    config = LearnerConfig(execution_profile="a100-v1", max_queries=8, attention_chunk_tokens=8)
    model = TinyLearner(config, rng=torch.Generator().manual_seed(7))
    recipe = LinearRecipe(rows=16, context_rows=8, features=4, signal_features=4)
    views = [
        generate_linear(recipe, seed=3, task_id=i).episode().predictor_view() for i in range(2)
    ]

    def run(enabled: bool) -> tuple[torch.Tensor, torch.Tensor]:
        model.set_activation_checkpointing(enabled)
        model.zero_grad(set_to_none=True)
        predictions = torch.stack([p.raw for p in model.forward_batch(views)])
        predictions.sum().backward()  # pyright: ignore[reportUnknownMemberType]
        assert model.columns.grad is not None
        return predictions.detach(), model.columns.grad.clone()

    torch.testing.assert_close(run(False), run(True))


def test_tensor_compute_matches_packed_group_for_mfu() -> None:
    from r0.modules.model import pack_input, tensor_forward

    config = LearnerConfig(execution_profile="a100-v1", max_queries=8)
    model = TinyLearner(config, rng=torch.Generator().manual_seed(7))
    recipe = LinearRecipe(rows=16, context_rows=8, features=4, signal_features=4)
    views = [
        generate_linear(recipe, seed=3, task_id=i).episode().predictor_view() for i in range(2)
    ]
    packed = [pack_input(view, config, torch.device("cpu")) for view in views]
    tensors = [
        torch.stack([getattr(p, name) for p in packed])
        for name in ("numeric", "category", "state", "kinds", "targets")
    ]
    result = tensor_forward(model, *tensors, regression=True)
    torch.testing.assert_close(result, torch.stack([p.raw for p in model.forward_batch(views)]))


def test_mfu_uses_training_flops_and_a100_dense_peak() -> None:
    from r0.modules.model import training_rates

    rates = training_rates(forward_flops=13_000_000_000_000, tables=8, seconds=2.0)
    assert rates == {"tables_per_second": 4.0, "tflops": 156.0, "mfu": 0.5}


def test_shape_windows_keep_order_and_cover_partial_groups() -> None:
    from r0.modules.model import shape_microbatches

    a = generate_linear(LinearRecipe(), seed=4, task_id=1).episode().predictor_view()
    b = generate_linear(LinearRecipe(features=9), seed=4, task_id=2).episode().predictor_view()
    views = [a, b] * 16 + [a] * 5
    plan = shape_microbatches(views, window=32, microbatch=8)
    assert [len(group) for group in plan] == [8, 8, 8, 8, 5]
    assert plan[0] == tuple(range(0, 16, 2))
    assert plan[-1] == tuple(range(32, 37))
    assert sorted(i for group in plan for i in group) == list(range(len(views)))
    with pytest.raises(ValueError, match="window"):
        shape_microbatches(views, window=128, microbatch=8)


def test_fixed_batch_tail_keeps_valid_predictions_and_discards_padding() -> None:
    config = LearnerConfig(execution_profile="a100-v1", max_queries=8)
    model = TinyLearner(config, rng=torch.Generator().manual_seed(7))
    recipe = LinearRecipe(rows=16, context_rows=8, features=4, signal_features=4)
    views = [
        generate_linear(recipe, seed=3, task_id=i).episode().predictor_view() for i in range(3)
    ]
    with torch.no_grad():
        reference = model.forward_batch(views)
        model.fixed_batches = True
        actual = model.forward_batch(views)
    assert len(actual) == 3
    for a, b in zip(actual, reference, strict=True):
        torch.testing.assert_close(a.raw, b.raw)


def test_bfloat16_regression_loss_uses_fp32() -> None:
    config = LearnerConfig(execution_profile="a100-v1", max_queries=8)
    model = TinyLearner(config, rng=torch.Generator().manual_seed(7))
    recipe = LinearRecipe(rows=16, context_rows=8, features=4, signal_features=4)
    episode = generate_linear(recipe, seed=42, task_id=1).episode()
    prediction = model(episode.predictor_view())
    reduced = replace(prediction, raw=prediction.raw.bfloat16())
    loss = query_loss(reduced, episode)
    assert loss.dtype == torch.float32
    assert torch.isfinite(loss)
    assert all(p.dtype == torch.float32 for p in model.parameters())


def test_mfu_forward_count_matches_cpu_matrix_operations() -> None:
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from torch.utils.flop_counter import FlopCounterMode

    from r0.modules.model import regression_flops, tensor_forward

    config = LearnerConfig(execution_profile="a100-v1", max_queries=8)
    model = TinyLearner(config, rng=torch.Generator().manual_seed(7)).eval()
    x = torch.ones(2, 16, 4)
    with sdpa_kernel(SDPBackend.MATH), FlopCounterMode(display=False) as counter:
        tensor_forward(model, x, x.long(), x.long(), x[:, 0].long(), x[:, :8, :1], regression=True)
    assert counter.get_total_flops() == 2 * regression_flops(config, 16, 4, 8)


def test_multi_chunk_attention_matches_single_chunk_without_singleton_copies() -> None:
    from unittest.mock import patch

    from r0.modules.model import tensor_forward

    x = torch.linspace(-1, 1, 2 * 24 * 5).reshape(2, 24, 5)
    zeros = torch.zeros_like(x, dtype=torch.long)

    def evaluate(tokens: int) -> list[torch.Tensor]:
        config = LearnerConfig(
            execution_profile="a100-v1", max_features=5, attention_chunk_tokens=tokens
        )
        model = TinyLearner(config, rng=torch.Generator().manual_seed(7))
        output = tensor_forward(model, x, zeros, zeros, zeros[:, 0], x[:, :16, :1], regression=True)
        output.square().mean().backward()  # pyright: ignore[reportUnknownMemberType]
        return [output.detach(), *(p.grad for p in model.parameters() if p.grad is not None)]

    expected = evaluate(4096)
    with patch.object(torch, "cat", wraps=torch.cat) as cat:
        actual = evaluate(32)
    assert all(len(call.args[0]) > 1 for call in cat.call_args_list)
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
