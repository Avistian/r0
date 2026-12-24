"""The observation path must leave the training scalar and every gradient unchanged."""

from importlib import import_module

import pytest
import torch

pytestmark = pytest.mark.usefixtures("pretrain_scripts")


@pytest.mark.parametrize("classes", [True, False])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_one_pass_objectives_equal_standalone_tables(classes: bool, dtype: torch.dtype) -> None:
    learner = import_module("graph_supply.learner")
    gen = torch.Generator().manual_seed(887)
    out = torch.randn(4, 17, 10 if classes else 999, generator=gen, dtype=dtype)
    truth = (
        torch.randint(0, 3, (4, 17), generator=gen)
        if classes
        else torch.randn(4, 17, generator=gen)
    )
    raw = out.requires_grad_()
    expected = learner.loss(raw, truth)
    grad = torch.autograd.grad(expected, raw)[0]
    values: list[torch.Tensor] = []
    observed = learner.loss(raw, truth, table_values=values)
    derivative = torch.autograd.grad(observed, raw)[0]
    assert torch.equal(expected, observed)
    assert torch.equal(grad, derivative)
    (per,) = values
    assert per.shape == (4,)
    assert per.dtype == torch.float32
    assert not per.requires_grad
    target = torch.stack(
        [learner.loss(x[None], y[None]).float() for x, y in zip(out, truth, strict=True)]
    )
    tolerance = 0.02 if dtype == torch.bfloat16 else 1e-6
    torch.testing.assert_close(per, target, atol=tolerance, rtol=tolerance)
    assert per.max().item() > per.min().item()
    assert learner.read_loss(observed, values, 4) == (
        expected.item(),
        {"table_loss": [per[i].item() for i in range(4)]},
    )


def test_none_preserves_existing_interface_and_wrong_size_is_rejected() -> None:
    learner = import_module("graph_supply.learner")
    scalar = torch.tensor(1.0, requires_grad=True)
    assert learner.read_loss(scalar, None, 2) == (1, {})
    for malformed in ([], [torch.tensor([1.0])], [torch.tensor([0.0, float("inf")])]):
        with pytest.raises(ValueError, match="table"):
            learner.read_loss(scalar, malformed, 2)
