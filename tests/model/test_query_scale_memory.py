"""Production query gates keep their FP32 values and recompute hidden features."""

import pytest
import torch

from r0.modules import model


def test_gate_retains_only_its_bf16_input_for_backward() -> None:
    net = model.TabICLv2(
        model.TabICLv2Config("regression", "paper", v2_layout=True),
        rng=torch.Generator().manual_seed(7),
    )
    net.use_fp32_query_scaling(recompute=True)
    gates = [m for m in net.modules() if isinstance(m, model.QueryScale)]
    assert len(gates) == 15
    for gate, dim in ((gates[0], 16), (gates[-1], 64)):
        q = torch.randn(2, 128, 8, dim, dtype=torch.bfloat16, requires_grad=True).transpose(1, 2)
        captured: list[torch.Tensor] = []

        def save(x: torch.Tensor, stores: list[torch.Tensor] = captured) -> torch.Tensor:
            stores.append(x)
            return x

        with (
            torch.autograd.graph.saved_tensors_hooks(save, lambda x: x),
            torch.autocast("cpu", dtype=torch.bfloat16),
        ):
            raw = gate(q, 400)
        assert [x.data_ptr() for x in captured if x.numel()] == [q.data_ptr()]
        assert raw.dtype == q.dtype
        raw.float().square().mean().backward()


@pytest.mark.parametrize("classification", [False, True])
@pytest.mark.parametrize("outer", ["first", "tiled", "resident"])
def test_query_recompute_preserves_forward_and_every_gradient(
    classification: bool,
    outer: str,
) -> None:
    cfg = model.TabICLv2Config(
        "classification" if classification else "regression", "cpu", v2_layout=True
    )
    net = model.TabICLv2(cfg, rng=torch.Generator().manual_seed(100))
    generator = torch.Generator().manual_seed(412)
    x = torch.randn(3, 37, 11, generator=generator)
    y = torch.randint(0, 2, (3, 24), generator=generator) if classification else x[:, :24, 0]
    plan = model.TableSchedule(
        6,
        42,
        recompute=outer == "tiled",
        checkpoint_first=outer == "first",
        packed=True,
        pooled=True,
        bf16_grid=True,
    )
    # Exercise both MLPs with nonzero gate weights, including their input gradients.
    with torch.no_grad():
        for gate in net.modules():
            if isinstance(gate, model.QueryScale):
                for parameter in gate.gate.parameters():
                    parameter.uniform_(-0.05, 0.05, generator=generator)
    result: list[tuple[torch.Tensor, dict[str, torch.Tensor]]] = []
    for flag in (False, True):
        net.zero_grad(set_to_none=True)
        net.use_fp32_query_scaling(recompute=flag)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            raw = net.forward_prepared_tables(x, y, schedule=plan)
        raw.square().mean().backward()  # pyright: ignore[reportUnknownMemberType] -- upstream torch stub
        grads = {k: p.grad.clone() for k, p in net.named_parameters() if p.grad is not None}
        assert grads
        assert all(torch.isfinite(g).all() for g in grads.values())
        result.append((raw.detach(), grads))
    torch.testing.assert_close(result[0], result[1], rtol=0, atol=0)
