"""Model equivalence, checkpointed execution and precision contracts."""

from importlib import import_module
from typing import Any

import pytest
import torch

from r0.modules import model
from r0.modules.model import TabICLv2, TabICLv2Config


def test_prepared_tables_require_a_valid_split_and_matching_head() -> None:
    net = TabICLv2(
        TabICLv2Config(profile="cpu", task="regression", v2_layout=True),
        rng=torch.Generator().manual_seed(441),
    )
    features = torch.zeros(2, 32, 8)
    for targets in (
        torch.zeros(2, 32),
        torch.zeros(1, 24),
        torch.zeros(2, 24, 1),
        torch.ones(2, 24, dtype=torch.long),
    ):
        with pytest.raises(ValueError, match="invalid prepared|missing task head"):
            net.forward_prepared_tables(features, targets)


def test_prepared_tables_are_independent() -> None:
    net = TabICLv2(
        TabICLv2Config(profile="cpu", v2_layout=True), rng=torch.Generator().manual_seed(74)
    )
    rng = torch.Generator().manual_seed(745)
    values = torch.randn(2, 24, 11, generator=rng)
    support = torch.randint(0, 5, (2, 18), generator=rng)
    with torch.no_grad():
        raw = net.forward_prepared_tables(values, support)
        support[1].fill_(9)
        values[1].mul_(-4.0)
        changed = net.forward_prepared_tables(values, support)
    torch.testing.assert_close(raw[0], changed[0], rtol=0, atol=0)
    assert not torch.equal(raw[1], changed[1])
    support[1, 2] = 10
    with pytest.raises(ValueError, match="class"):
        net.forward_prepared_tables(values, support)


@pytest.mark.parametrize("classification", [True, False])
@pytest.mark.parametrize(("recompute", "first"), [(False, False), (False, True), (True, False)])
def test_query_reuse_keeps_outputs_and_every_gradient(
    classification: bool, recompute: bool, first: bool
) -> None:
    rng = torch.Generator().manual_seed(26955)
    task = "classification" if classification else "regression"
    net = model.TabICLv2(model.TabICLv2Config(profile="small", task=task, v2_layout=True), rng=rng)
    # Exercise nonzero query scaling gradients at the comparison point.
    with torch.no_grad():
        for name, value in net.named_parameters():
            if ".scale.gate.2.weight" in name:
                value.normal_(0, 0.02, generator=rng)
    x = torch.randn((3, 29, 13), generator=rng).requires_grad_()
    y = (
        torch.randint(0, 7, (3, 21), generator=rng)
        if classification
        else torch.randn((3, 21), generator=rng)
    )
    params = [x, *net.parameters()]
    expected = net.forward_prepared_tables(x, y)
    signal = torch.randn(expected.shape, generator=rng)
    reference = torch.autograd.grad((expected * signal).sum(), params)
    schedule = model.TableSchedule(
        columns=6,
        rows=13,
        recompute=recompute,
        checkpoint_first=first,
        packed=True,
        pooled=True,
        compact_queries=True,
    )
    actual = net.forward_prepared_tables(x, y, schedule=schedule)
    received = torch.autograd.grad((actual * signal).sum(), params)
    torch.testing.assert_close(actual, expected, atol=3e-6, rtol=4e-5)
    assert torch.count_nonzero(received[0][:, :21]) > 0
    assert torch.count_nonzero(received[0][:, 21:]) > 0
    for new, old in zip(received, reference, strict=True):
        torch.testing.assert_close(new, old, atol=4e-4, rtol=4e-4)


@pytest.mark.parametrize("classification", [False, True])
@pytest.mark.parametrize("checkpoint", [False, True])
def test_three_stage_tiles_preserve_predictions_and_all_training_gradients(
    classification: bool, checkpoint: bool
) -> None:
    rng = torch.Generator().manual_seed(415)
    net = model.TabICLv2(
        model.TabICLv2Config(
            profile="cpu", task="classification" if classification else "regression", v2_layout=True
        ),
        rng=rng,
    )
    x = torch.randn((2, 39, 23), generator=rng).requires_grad_()
    y = (
        torch.randint(0, 4, (2, 29), generator=rng)
        if classification
        else torch.randn((2, 29), generator=rng)
    )
    params = [x, *net.parameters()]
    baseline = net.forward_prepared_tables(x, y)
    probe = torch.randn(baseline.shape, generator=rng)
    before = torch.autograd.grad((baseline * probe).sum(), params)
    schedule = model.TableSchedule(columns=7, rows=11, recompute=checkpoint)
    actual = net.forward_prepared_tables(x, y, schedule=schedule)
    after = torch.autograd.grad((actual * probe).sum(), params)
    torch.testing.assert_close(actual, baseline, atol=2e-6, rtol=3e-5)
    for received, original in zip(after, before, strict=True):
        torch.testing.assert_close(received, original, atol=2e-4, rtol=2e-4)
    if not checkpoint:
        # A query or another table must not be able to change a prediction.
        with torch.no_grad():
            x[1].normal_(generator=rng)
            x[0, -1].fill_(123.0)
            alone = net.forward_prepared_tables(x, y, schedule=schedule)
            torch.testing.assert_close(alone[0, :-1], actual[0, :-1], rtol=0, atol=0)


def test_tiled_call_keeps_complete_stacks_and_only_bounds_independent_axes() -> None:
    rng = torch.Generator().manual_seed(417)
    net = model.TabICLv2(
        model.TabICLv2Config(profile="cpu", task="classification", v2_layout=True), rng=rng
    )
    x = torch.randn((1, 41, 17), generator=rng)
    y = torch.randint(0, 4, (1, 31), generator=rng)
    seen: dict[str, list[tuple[int, ...]]] = {}

    def capture(name: str) -> Any:
        def save(layer: Any, args: tuple[torch.Tensor, ...]) -> None:
            seen.setdefault(name, []).append(tuple(args[0].shape))

        return save

    net.column[0].register_forward_pre_hook(capture("columns"))
    net.row[0].register_forward_pre_hook(capture("rows"))
    net.icl[0].register_forward_pre_hook(capture("icl"))
    with torch.no_grad():
        net.forward_prepared_tables(
            x, y, schedule=model.TableSchedule(columns=7, rows=11, recompute=True)
        )
    assert seen["columns"] == [(7, 41, 16), (7, 41, 16), (3, 41, 16)]
    assert seen["rows"] == [(11, 21, 16)] * 3 + [(8, 21, 16)]
    assert seen["icl"] == [(1, 41, 64)]
    with pytest.raises(ValueError, match="tile"):
        model.TableSchedule(columns=0, rows=11, recompute=True)


def test_bf16_grid_requires_bf16_autocast() -> None:
    rng = torch.Generator().manual_seed(509)
    net = model.TabICLv2(
        model.TabICLv2Config(profile="cpu", task="classification", v2_layout=True), rng=rng
    )
    x = torch.randn((1, 25, 11), generator=rng)
    y = torch.randint(0, 2, (1, 19), generator=rng)
    schedule = model.TableSchedule(8, 12, bf16_grid=True)
    with pytest.raises(ValueError, match="BF16 autocast"):
        net.forward_prepared_tables(x, y, schedule=schedule)


@pytest.mark.parametrize("classification", [True, False])
@pytest.mark.parametrize("checkpoint", [False, True])
def test_bf16_storage_keeps_parameter_gradients_and_losses_in_float32(
    classification: bool,
    checkpoint: bool,
) -> None:
    rng = torch.Generator().manual_seed(509)
    net = model.TabICLv2(
        model.TabICLv2Config(
            profile="small",
            task="classification" if classification else "regression",
            v2_layout=True,
        ),
        rng=rng,
    )
    x = torch.randn((2, 61, 23), generator=rng).requires_grad_()
    y = (
        torch.randint(0, 2, (2, 48), generator=rng)
        if classification
        else torch.randn((2, 48), generator=rng)
    )
    before = model.TableSchedule(8, 24, checkpoint, packed=True, pooled=True)
    after = model.TableSchedule(8, 24, checkpoint, packed=True, pooled=True, bf16_grid=True)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        normal = net.forward_prepared_tables(x, y, schedule=before)
    probe = torch.randn(normal.shape, generator=rng)
    params = [x, *net.parameters()]
    expected = torch.autograd.grad((normal * probe).sum(), params)
    kinds: list[torch.dtype] = []

    def observe(layer: Any, args: tuple[torch.Tensor, ...]) -> None:
        kinds.append(args[0].dtype)

    net.column[0].register_forward_pre_hook(observe)
    net.row[0].register_forward_pre_hook(observe)
    net.get_submodule("row.0.ff.1").register_forward_pre_hook(observe)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        candidate = net.forward_prepared_tables(x, y, schedule=after)
    assert candidate.dtype == torch.float32
    actual = torch.autograd.grad((candidate * probe).sum(), params)
    assert all(t.dtype == torch.float32 for t in actual)
    assert all(torch.isfinite(t).all() for t in actual)
    assert set(kinds) == {torch.bfloat16}

    def norm(t: torch.Tensor) -> torch.Tensor:
        return t.square().sum().sqrt()

    gap = norm(candidate - normal) / norm(normal)
    baseline = torch.cat([v.flatten() for v in expected])
    err = norm(torch.cat([v.flatten() for v in actual]) - baseline) / norm(baseline)
    assert gap < 0.03
    assert err < 0.05


def test_native_bf16_normalization_never_receives_mixed_operands(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # CUDA rejects a mixed affine dtype which can pass on a CPU.
    f = import_module("torch.nn.functional")
    normal = f.layer_norm
    seen: list[torch.Size] = []

    def strict(
        x: torch.Tensor,
        shape: Any,
        weight: torch.Tensor | None,
        bias: torch.Tensor | None,
        eps: float,
    ) -> torch.Tensor:
        if x.dtype == torch.bfloat16 and not torch.is_autocast_enabled(x.device.type):
            seen.append(x.shape)
            assert weight is not None
            assert weight.dtype == x.dtype
            assert bias is None or bias.dtype == x.dtype
        return normal(x, shape, weight, bias, eps)

    monkeypatch.setattr(f, "layer_norm", strict)
    rng = torch.Generator().manual_seed(765)
    net = model.TabICLv2(
        model.TabICLv2Config(profile="cpu", task="classification", v2_layout=True), rng=rng
    )
    x = torch.randn(1, 21, 11, generator=rng)
    y = torch.randint(0, 2, (1, 16), generator=rng)
    schedule = model.TableSchedule(11, 21, False, packed=True, pooled=True, bf16_grid=True)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = net.forward_prepared_tables(x, y, schedule=schedule)
    assert seen
    gradients = torch.autograd.grad(out.square().mean(), tuple(net.parameters()))
    assert all(p.dtype == torch.float32 for p in net.parameters())
    assert all(g.dtype == torch.float32 for g in gradients)
