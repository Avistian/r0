"""Attention for the clean-room TabICLv2 implementation (Qu et al., §3 and Appendix A)."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint  # pyright: ignore[reportUnknownVariableType] -- upstream torch stub

from .layers import Linear, parameter


class QueryScale(nn.Module):
    """QASSMax scales projected queries before ordinary scaled dot-product attention."""

    def __init__(self, width: int, heads: int, rng: torch.Generator) -> None:
        super().__init__()
        dim = width // heads
        first, last = Linear(1, 64, rng), Linear(64, width, rng)
        gate_in, gate_out = Linear(dim, 64, rng), Linear(64, dim, rng)
        self.base = nn.Sequential(first, nn.GELU(), last)
        self.gate = nn.Sequential(gate_in, nn.GELU(), gate_out)
        self.fp32 = False
        self.recompute = False
        # Start near ordinary attention while retaining a nonzero length gradient.
        with torch.no_grad():
            last.weight.mul_(0.025)
            last.bias.fill_(1)
            gate_out.weight.zero_()
            gate_out.bias.zero_()

    def forward(self, query: torch.Tensor, length: int) -> torch.Tensor:
        if not self.fp32:
            return self._scale(query, length)
        if self.recompute and self.training and torch.is_grad_enabled():
            # Include the FP32 cast inside the checkpoint. Only the original
            # projected query survives forward. Neither MLP uses randomness.
            value = checkpoint(
                self._full_precision, query, length, use_reentrant=False, preserve_rng_state=False
            )
            assert isinstance(value, torch.Tensor)
            return value
        return self._full_precision(query, length)

    def _full_precision(self, query: torch.Tensor, length: int) -> torch.Tensor:
        with torch.autocast(query.device.type, enabled=False):
            return self._scale(query.float(), length).to(query.dtype)

    def _scale(self, query: torch.Tensor, length: int) -> torch.Tensor:
        if torch.compiler.is_compiling():
            # Keep the actual key length symbolic. Python math.log would guard
            # on its value and force a new graph for every context length.
            n = torch.scalar_tensor(length, dtype=torch.float64, device=query.device)
            length_feature = n.log().to(query.dtype).view(1)
        else:
            length_feature = query.new_full((1,), math.log(length))
        base = self.base(length_feature).reshape(query.size(-3), 1, query.size(-1))
        return query * base * (1 + self.gate(query).tanh())


def rotate(x: torch.Tensor, *, v2_layout: bool = False, slots: int = 0) -> torch.Tensor:
    """Apply RoPE along the feature sequence including the four leading CLS positions."""
    dim = x.size(-1)
    base = 100000.0 if v2_layout else 10000.0
    frequency = base ** (-torch.arange(0, dim, 2, device=x.device).float() / dim)
    position = torch.arange(x.size(-2), device=x.device).float()
    if slots:
        # CLS still uses 0..3 and the first feature still uses 4. Extra
        # receivers sit at -slots..-1 on both sides of the attention map.
        following = position - slots
        suffix = torch.where(position < 4 + slots, following - 4, following)
        position = torch.where(position < 4, position, suffix)
    phase = torch.outer(position, frequency)
    sine, cosine = phase.sin().to(x.dtype), phase.cos().to(x.dtype)
    if v2_layout:
        # The published checkpoints pair the first half with the second half.
        left, right = x.chunk(2, dim=-1)
        return torch.cat((left * cosine - right * sine, left * sine + right * cosine), -1)
    real, imag = x[..., ::2], x[..., 1::2]
    return torch.stack((real * cosine - imag * sine, real * sine + imag * cosine), -1).flatten(-2)


def _grid_norm(layer: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Keep the live grid in BF16 while leaving the optimizer's parameters in FP32."""
    if not isinstance(layer, nn.LayerNorm) or x.dtype != torch.bfloat16:
        raise ValueError("the low precision schedule requires BF16 LayerNorm operands")

    # Native CUDA LayerNorm requires matching input and affine dtypes. The
    # optimizer retains its original parameters through the differentiable casts.
    def affine(value: torch.Tensor | None) -> torch.Tensor | None:
        return None if value is None else value.to(x.dtype)

    with torch.autocast(x.device.type, enabled=False):
        return F.layer_norm(
            x, layer.normalized_shape, affine(layer.weight), affine(layer.bias), layer.eps
        )


def _residual(source: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # Share this cast so the two gradient paths combine in FP32.
    full = source.float()
    mean = full.mean(-2, keepdim=True)
    return (full - mean).to(source.dtype), mean


def centered_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Keep the original output while centering the BF16 backward pass.

    Subtracting the same key from each support row shifts a query's logits
    by one constant. Subtracting a common value shifts the output by that
    value. In exact arithmetic both paths compute the same function and
    derivative. BF16 rounding of centered operands can change subsequent
    activations, so retain the ordinary result on the forward path.
    """
    with torch.no_grad():
        native = F.scaled_dot_product_attention(q, k, v)
    keys, _ = _residual(k)
    values, offset = _residual(v)
    result = F.scaled_dot_product_attention(q, keys, values)
    stable = (result.float() + offset).to(result.dtype)
    # Subtract before adding to avoid rounding the native activation.
    # Only the centered call retains tensors for backward.
    return native + (stable - stable.detach())


class Block(nn.Module):
    """Pre-norm transformer with independent receivers and a restricted key/value source."""

    def __init__(
        self,
        width: int,
        heads: int,
        bias: bool,
        rng: torch.Generator,
        *,
        scalable: bool = False,
        rotary: bool = False,
        v2_layout: bool = False,
    ) -> None:
        super().__init__()
        self.heads = heads
        self.rotary = rotary
        self.center_support = False
        self.v2_layout = v2_layout
        self.norm = nn.LayerNorm(width, bias=bias)
        self.q = Linear(width, width, rng)
        self.k = Linear(width, width, rng)
        self.v = Linear(width, width, rng)
        self.scale = QueryScale(width, heads, rng) if scalable else None
        self.out = Linear(width, width, rng)
        self.ff = nn.Sequential(
            nn.LayerNorm(width, bias=bias),
            Linear(width, 2 * width, rng),
            nn.GELU(),
            Linear(2 * width, width, rng),
        )

    def split(self, x: torch.Tensor) -> torch.Tensor:
        return x.reshape(*x.shape[:-1], self.heads, -1).transpose(-3, -2)

    @staticmethod
    def _project(x: torch.Tensor, *layers: Linear) -> tuple[torch.Tensor, ...]:
        """One matrix multiply, keeping the optimizer's original parameter tensors."""
        weight = torch.cat([layer.weight for layer in layers])
        bias = torch.cat([layer.bias for layer in layers])
        return F.linear(x, weight, bias).chunk(len(layers), dim=-1)

    def forward(
        self,
        x: torch.Tensor,
        source: torch.Tensor | None = None,
        *,
        context: int | None = None,
        pooled: bool = False,
        packed: bool = False,
        bf16_grid: bool = False,
        share_queries: bool = False,
        row_slots: int = 0,
    ) -> torch.Tensor:
        normalized = _grid_norm(self.norm, x) if bf16_grid else self.norm(x)
        keys = normalized
        if source is not None:
            keys = _grid_norm(self.norm, source) if bf16_grid else self.norm(source)
        if context is not None:
            keys = keys[..., :context, :]
        if pooled:
            # Only the last row block can discard the other receivers. Keys,
            # values and the RoPE coordinates of the leading CLS tokens stay put.
            normalized = normalized[..., :4, :]
            x = x[..., :4, :]
        if packed and keys is normalized:
            queries, key, value = self._project(normalized, self.q, self.k, self.v)
        elif packed:
            queries = self.q(normalized)
            key, value = self._project(keys, self.k, self.v)
        else:
            queries, key, value = self.q(normalized), self.k(keys), self.v(keys)
        q, k, v = self.split(queries), self.split(key), self.split(value)
        if self.rotary:
            q = rotate(q, v2_layout=self.v2_layout, slots=0 if pooled else row_slots)
            k = rotate(k, v2_layout=self.v2_layout, slots=row_slots)
        if self.scale is not None:
            q = self.scale(q, k.size(-2))
        if share_queries:
            # The inducing vectors, projection and length scale do not depend
            # on a column. The attention output and residual MLP still do.
            if source is None or q.size(0) != 1:
                raise ValueError("expected one common set of inducing queries")
            q = q.expand(k.size(0), -1, -1, -1)
        if (
            self.center_support
            and self.training
            and torch.is_grad_enabled()
            and q.dtype == torch.bfloat16
        ):
            value = centered_attention(q, k, v)
        else:
            value = F.scaled_dot_product_attention(q, k, v)
        x = x + self.out(value.transpose(-3, -2).flatten(-2))
        if bf16_grid:
            z = _grid_norm(self.ff[0], x)
            return x + self.ff[3](self.ff[2](self.ff[1](z)))
        return x + self.ff(x)


class InducedColumn(nn.Module):
    def __init__(
        self, width: int, heads: int, count: int, bias: bool, rng: torch.Generator
    ) -> None:
        super().__init__()
        self.inducing = parameter((count, width), rng)
        self.summarize = Block(width, heads, bias, rng, scalable=True)
        self.broadcast = Block(width, heads, bias, rng)

    def forward(
        self,
        columns: torch.Tensor,
        context: int,
        *,
        packed: bool = False,
        bf16_grid: bool = False,
        share_queries: bool = False,
    ) -> torch.Tensor:
        inducing = self.inducing.to(torch.bfloat16) if bf16_grid else self.inducing
        queries = (
            inducing.unsqueeze(0) if share_queries else inducing.expand(columns.size(0), -1, -1)
        )
        summary = self.summarize(
            queries,
            columns[:, :context],
            packed=packed,
            bf16_grid=bf16_grid,
            share_queries=share_queries,
        )
        return self.broadcast(columns, summary, packed=packed, bf16_grid=bf16_grid)
