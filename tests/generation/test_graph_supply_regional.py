"""A new context length must not trigger whole-block specialization."""

import sys
from importlib import import_module
from typing import Any

import pytest
import torch


@pytest.fixture
def regional(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("graph_supply.step_training")


@pytest.mark.parametrize("kind", ["column", "icl"])
def test_query_scale_uses_real_context_without_specializing_the_graph(
    regional: Any, kind: str
) -> None:
    layer = import_module("graph_supply.learner")
    model = layer.Training(True, device=torch.device("cpu"), profile="cpu", optimizer="adamw")
    net = model.net
    block = getattr(net, kind)[0]
    width = net.cls.shape[-1] * (4 if kind == "icl" else 1)
    builds: list[Any] = []

    def backend(program: Any, inputs: Any) -> Any:
        builds.append(program)
        return program.forward

    forward = torch.compile(block, backend=backend, dynamic=True, fullgraph=True)
    rng = torch.Generator().manual_seed(728)
    for n in (33, 41, 58, 69):
        x = torch.randn(3, n, width, generator=rng, requires_grad=True)
        a = block(x, context=n * 3 // 4, packed=True)
        b = forward(x, context=n * 3 // 4, packed=True)
        torch.testing.assert_close(b, a, rtol=0.0, atol=0.0)
        weights = torch.randn(a.shape, generator=rng)
        torch.testing.assert_close(
            torch.autograd.grad(b, x, weights)[0],
            torch.autograd.grad(a, x, weights)[0],
            rtol=0.0,
            atol=0.0,
        )
    assert len(builds) == 1


def test_checkpoint_only_the_first_column_block_preserves_updates(regional: Any) -> None:
    from r0.modules.model import TableSchedule

    layer = import_module("graph_supply.learner")
    model = layer.Training(True, device=torch.device("cpu"), profile="cpu", optimizer="adamw")
    rng = torch.Generator().manual_seed(971)
    x = torch.randn(2, 23, 7, generator=rng)
    y = torch.randint(0, 3, (2, 23), generator=rng)
    batch = layer.Tensors(x, y[:, :16], y[:, 16:])

    def grad(first: bool) -> tuple[torch.Tensor, ...]:
        objective = model.objective(
            batch,
            schedule=TableSchedule(
                columns=5,
                rows=17,
                recompute=False,
                packed=True,
                pooled=True,
                checkpoint_first=first,
            ),
        )
        return torch.autograd.grad(objective, tuple(model.net.parameters()))

    torch.testing.assert_close(grad(True), grad(False), rtol=0.0, atol=0.0)
    with pytest.raises(ValueError, match="tile"):
        TableSchedule(columns=8, rows=40, recompute=True, checkpoint_first=True)


def test_full_flash_breakdown_uses_the_entire_table_and_actual_repetition_count(
    regional: Any,
) -> None:
    probe = import_module("graph_supply.regional")
    demand = import_module("graph_supply.demand")

    assert probe.calls(4096, 512) == {
        "summarize": (3, (512, 128, 3072, 16)),
        "broadcast": (3, (512, 4096, 128, 16)),
        "row": (2, (4096, 516, 516, 16)),
        "pool": (1, (4096, 4, 516, 16)),
        "context": (12, (1, 4096, 3072, 64)),
    }
    assert probe.calls(60000, 512)["context"] == (12, (1, 60000, 48000, 64))
    assert probe.budget_s(4096, 512) == pytest.approx(
        3 * demand.forward_flops(4096, 512, 3072, True, pooled=True) / (0.3 * 312e12)
    )
    funds = import_module("graph_supply.gpu_budget")
    assert funds.resources("regional")["max_containers"] == 1
    assert 0 < funds.maximum_usd("regional") < 2
