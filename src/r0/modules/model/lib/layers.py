"""Clean-room attention components; every random weight uses the supplied RNG."""

import math
from contextlib import nullcontext

import torch
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.checkpoint import checkpoint  # pyright: ignore[reportUnknownVariableType] -- upstream torch stub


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
    def __init__(
        self,
        width: int,
        heads: int,
        rng: torch.Generator,
        *,
        scaled: bool = False,
        chunk_tokens: int = 262_144,
    ) -> None:
        super().__init__()
        self.scaled = scaled
        self.activation_checkpointing = True
        self.chunk_tokens = chunk_tokens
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
        if not self.scaled or name:
            return self._compute(receivers, source, trace, name)
        # Chunk before normalization, Q/K/V projection and the feed-forward
        # network. Chunking only SDPA would leave those full-size allocations.
        shape = receivers.shape
        receivers = receivers.reshape(-1, *receivers.shape[-2:])
        source = source.reshape(-1, *source.shape[-2:])
        if len(receivers) != len(source):
            raise ValueError("attention requires matching independent sequences")
        sequences = max(1, min(32_768, self.chunk_tokens // max(shape[-2], source.shape[-2])))
        outputs: list[torch.Tensor] = []
        for start in range(0, len(receivers), sequences):
            queries = receivers[start : start + sequences]
            keys = source[start : start + sequences]
            parts: list[torch.Tensor] = []
            for offset in range(0, queries.shape[-2], self.chunk_tokens):
                query = queries[:, offset : offset + self.chunk_tokens]
                if self.activation_checkpointing and self.training and torch.is_grad_enabled():
                    result = checkpoint(self._compute, query, keys, {}, "", use_reentrant=False)
                else:
                    result = self._compute(query, keys, {}, "")
                parts.append(result)
            outputs.append(torch.cat(parts, dim=-2))
        return torch.cat(outputs).reshape(shape)

    def _compute(
        self,
        receivers: torch.Tensor,
        source: torch.Tensor,
        trace: dict[str, torch.Tensor],
        name: str,
    ) -> torch.Tensor:
        def split(x: torch.Tensor) -> torch.Tensor:
            return x.reshape(*x.shape[:-1], self.heads, self.width // self.heads).transpose(-3, -2)

        q = split(self.q(self.norm_q(receivers.float())))
        normalized_source = self.norm_kv(source.float())
        k, v = split(self.k(normalized_source)), split(self.v(normalized_source))
        weights: torch.Tensor | None = None
        if self.scaled and not name:
            shape = q.shape
            q4 = q.reshape(-1, *q.shape[-3:])
            k4 = k.reshape(-1, *k.shape[-3:])
            v4 = v.reshape(-1, *v.shape[-3:])
            # The upstream context manager omits its yielded dictionary type.
            backend = (  # pyright: ignore[reportUnknownVariableType]
                sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.CUDNN_ATTENTION])
                if q.is_cuda
                else nullcontext()
            )
            with backend:
                # CUDA attention kernels have a bounded batch grid. Chunk only
                # independent sequences, preserving every receiver/source pair.
                readout = torch.cat(
                    [
                        torch.nn.functional.scaled_dot_product_attention(
                            q4[i : i + 32_768], k4[i : i + 32_768], v4[i : i + 32_768]
                        )
                        for i in range(0, len(q4), 32_768)
                    ]
                ).reshape(shape)
        else:
            weights = torch.softmax(
                q @ k.transpose(-2, -1) / math.sqrt(self.width // self.heads), -1
            )
            readout = weights @ v
        combined = readout.transpose(-3, -2).reshape(*receivers.shape)
        x = receivers + self.output(combined)
        if name:
            assert weights is not None
            trace[name + ".weights"] = weights.detach()
            trace[name + ".q"] = q.detach()
            trace[name + ".k"] = k.detach()
            trace[name + ".v"] = v.detach()
            trace[name + ".readout"] = readout.detach()
        return x + self.down(torch.nn.functional.gelu(self.up(self.norm_ff(x.float()))))
