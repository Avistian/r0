"""Optional reference initialization for the three-stage backbone."""

import math

import torch


def _label_initialization(net):
    """Give the last attention layer and heads a common basis for the context labels."""
    last = net.icl[-1]
    d = last.v.weight.shape[0]
    tasks = [head for head in (net.classification, net.regression) if head is not None]
    vectors = [head.late.weight.reshape(-1, d) for head in tasks]
    labels = torch.cat(vectors)
    basis = torch.linalg.qr((labels - labels.mean(1, keepdim=True)).T, mode="reduced").Q
    projection = basis @ basis.T
    # Match queries and keys in the orthogonal complement. Pass the label
    # coordinates through the value branch. All projections remain trainable.
    last.q.weight.sub_(last.q.weight @ projection)
    last.k.weight.copy_(last.q.weight)
    last.v.weight.copy_(projection)
    last.out.weight.copy_(projection)
    eye = torch.eye(d)
    for task, embedding, axes in zip(
        tasks, vectors, basis.T.split([len(v) for v in vectors]), strict=True
    ):
        embedding.copy_(axes * math.sqrt(d))
        # GELU(x) - GELU(-x) = x, giving a linear decoder at initialization.
        task.head[0].weight.copy_(torch.cat((eye, -eye)))
        factor = 4.0 if task is net.classification else 1.0
        decoder = axes * (factor / math.sqrt(d))
        task.head[-1].weight.copy_(torch.cat((decoder, -decoder), dim=1))


@torch.no_grad()
def initialize(net, mode):
    """Adjust initial weights only. No weights are frozen or tied during training."""
    if mode == "default":
        return
    if mode not in ("zero", "scaled", "aligned", "labels"):
        raise ValueError("unknown initialization")
    factor = 0.0 if mode == "zero" else 0.1
    columns = [block for layer in net.column for block in (layer.summarize, layer.broadcast)]
    for block in (*columns, *net.row, *net.icl):
        block.out.weight.mul_(factor)
        block.ff[-1].weight.mul_(factor)
    if mode in ("aligned", "labels"):
        for block in net.icl:
            block.k.weight.copy_(block.q.weight)
    if mode == "labels":
        _label_initialization(net)
