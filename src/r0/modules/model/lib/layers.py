"""Clean-room attention components; every random weight uses the supplied RNG."""

import math

import torch
from torch import nn


def parameter(shape: tuple[int, ...], rng: torch.Generator, scale: float = 0.02) -> nn.Parameter:
    return nn.Parameter(torch.randn(shape, generator=rng, device="cpu") * scale)


class Linear(nn.Module):
    def __init__(self, inputs: int, outputs: int, rng: torch.Generator) -> None:
        super().__init__()
        self.weight = parameter((outputs, inputs), rng, inputs**-0.5)
        self.bias = nn.Parameter(torch.zeros(outputs))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.linear(x, self.weight, self.bias)


class AttentionBlock(nn.Module):
    def __init__(self, width: int, heads: int, rng: torch.Generator) -> None:
        super().__init__()
        self.heads = heads
        self.width = width
        self.q = Linear(width, width, rng)
        self.k = Linear(width, width, rng)
        self.v = Linear(width, width, rng)
        self.output = Linear(width, width, rng)
        self.norm_q = nn.LayerNorm(width)
        self.norm_kv = nn.LayerNorm(width)
        self.norm_ff = nn.LayerNorm(width)
        self.up = Linear(width, 2 * width, rng)
        self.down = Linear(2 * width, width, rng)

    def forward(
        self,
        receivers: torch.Tensor,
        source: torch.Tensor,
        trace: dict[str, torch.Tensor],
        name: str,
    ) -> torch.Tensor:
        def split(x: torch.Tensor) -> torch.Tensor:
            return x.reshape(*x.shape[:-1], self.heads, self.width // self.heads).transpose(-3, -2)

        q = split(self.q(self.norm_q(receivers)))
        normalized_source = self.norm_kv(source)
        k, v = split(self.k(normalized_source)), split(self.v(normalized_source))
        weights = torch.softmax(q @ k.transpose(-2, -1) / math.sqrt(self.width // self.heads), -1)
        readout = weights @ v
        combined = readout.transpose(-3, -2).reshape(*receivers.shape)
        x = receivers + self.output(combined)
        if name:
            trace[name + ".weights"] = weights.detach()
            trace[name + ".q"] = q.detach()
            trace[name + ".k"] = k.detach()
            trace[name + ".v"] = v.detach()
            trace[name + ".readout"] = readout.detach()
        return x + self.down(torch.nn.functional.gelu(self.up(self.norm_ff(x))))
