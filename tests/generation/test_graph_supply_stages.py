"""Execution at the three requested heights must preserve the trained function."""

import sys
from importlib import import_module
from typing import Any

import pytest
import torch

from r0.modules import model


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


def test_real_stages_and_accounting_use_the_declared_shapes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    demand = import_module("graph_supply.demand")
    assert demand.STAGES == (4096, 25000, 60000)
    assert [demand.context_size(n) for n in demand.STAGES] == [3072, 18750, 48000]


def test_stage_packet_measures_both_specialists_without_changing_the_width(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    app = import_module("graph_supply.a100")
    gpu = import_module("graph_supply.gpu_budget")
    from decimal import Decimal

    cases = app.stage_cases()
    assert len(cases) == 6
    assert {(c.rows, c.classification) for c in cases} == {
        (n, cls) for n in (4096, 25000, 60000) for cls in (True, False)
    }
    for case in cases:
        req = app.request(case)
        assert req.rows == case.rows
        assert bool(req.classes) == case.classification
        assert case.width == 512
        assert case.steps >= 4
        assert case.warmup >= 2
        schedule = app.settings(case)["schedule"]
        assert schedule.recompute == (case.rows > 4096)
    assert gpu.maximum_usd("stages") < Decimal("2")
    assert gpu.resources("stages")["gpu"] == "A100-80GB"
