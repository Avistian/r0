"""An isolated CPU experiment on explicitly binary microbatches."""

from importlib import import_module

import pytest
import torch
from torch.nn import functional as F


def test_binary_pair_log_loss_matches_direct_enumeration(pretrain_scripts: None):
    pair = import_module("pretrain.binary_rank").per_table
    x = torch.linspace(-1, 1, 3 * 6 * 10, dtype=torch.float64).reshape(3, 6, 10).clone()
    x[:, :, 1] = torch.tensor([1, 2, 0, -1, 1, 4])
    x.requires_grad_()
    y = torch.tensor([[0, 1, 1, 1, 0, 1], [1, 0, 0, 0, 0, 1], [1, 0, 1, 1, 1, 1]])
    z = x[:, :, 1] - x[:, :, 0]
    direct = torch.stack(
        [
            torch.stack([F.softplus(a - b) for a in p[t == 0] for b in p[t == 1]]).mean()
            for p, t in zip(z[:2], y[:2], strict=True)
        ]
    )
    out = pair(x, y)
    torch.testing.assert_close(out[:2], direct)
    assert out[2] == 0
    torch.testing.assert_close(
        torch.autograd.grad(out.sum(), x, retain_graph=True)[0],
        torch.autograd.grad(direct.sum(), x)[0],
    )
    torch.testing.assert_close(pair(x[:, :, [1, 0, *range(2, 10)]], 1 - y), out)
    torch.testing.assert_close(pair(x.flip(1), y.flip(1)), out)


def test_one_correctly_ranked_pair_beats_inversion(pretrain_scripts: None):
    pair = import_module("pretrain.binary_rank").per_table
    x = torch.zeros(1, 4, 10)
    y = torch.tensor([[0, 0, 1, 1]])
    x[:, :, 1] = torch.tensor([0, 0, 8, 8])
    assert pair(x, y).item() < 0.001
    assert pair(x, 1 - y).item() > 8
    assert pair(x, torch.zeros_like(y)).item() == 0


def test_rank_refuses_outside_its_binary_probe(pretrain_scripts: None):
    pair = import_module("pretrain.binary_rank").per_table
    y = torch.tensor([[1, 2, 0, 1]])
    x = torch.zeros(1, 4, 10)
    for v, t in [
        (x, y),
        (x, -y),
        (x, y.float()),
        (x, y[:, :-1]),
        (x[:, :, :2], y % 2),
        (x.long(), y % 2),
        (x.repeat(1, 65, 1), (y % 2).repeat(1, 65)),
        (x * float("inf"), y % 2),
    ]:
        with pytest.raises(ValueError, match="binary"):
            pair(v, t)
