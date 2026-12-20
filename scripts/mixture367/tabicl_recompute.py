"""Bound memory during a TabICLv2 pilot update by recomputing activations."""

from contextlib import contextmanager, nullcontext

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint


class Recompute(nn.Module):
    """Checkpoint an entire stack on independent columns or on an existing row chunk."""

    def __init__(self, layers, columns_per_chunk=8):
        super().__init__()
        self.layers = layers
        self.columns_per_chunk = columns_per_chunk

    def forward(self, inputs, *args):
        def stack(x):
            for layer in self.layers:
                x = layer(x, *args)
            return x

        if not args:  # Row attention is already chunked along rows.
            return checkpoint(stack, inputs, use_reentrant=False)
        return torch.cat(
            [
                checkpoint(stack, chunk, use_reentrant=False)
                for chunk in inputs.split(self.columns_per_chunk, dim=0)
            ]
        )


@contextmanager
def recompute(net, *, columns_per_chunk=8):
    """Wrap one single-threaded training pass. Always restore the original state-dict layout."""
    if type(columns_per_chunk) is not int or columns_per_chunk < 1:
        raise ValueError("positive column tile required")
    columns, rows = net.column, net.row
    try:
        net.column = nn.ModuleList([Recompute(columns, columns_per_chunk)])
        net.row = nn.ModuleList([Recompute(rows)])
        yield
    finally:
        net.column, net.row = columns, rows


def activation_context(net, spec, width):
    """Keep ordinary tables in memory and recompute wide ones during backward."""
    enabled = spec.get("checkpoint_activations")
    if "checkpoint_above" in spec:
        cutoff = spec["checkpoint_above"]
        if not enabled or type(cutoff) is not int or cutoff < 0:
            raise ValueError("checkpoint threshold requires activation checkpointing and a width")
        enabled = width > cutoff
    return recompute(net) if enabled else nullcontext()
