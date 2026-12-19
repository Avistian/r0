"""Aggregate independent table gradients while preserving the original per-task weights."""

from contextlib import nullcontext

import torch

from r0.modules import model

from . import nominal, tabicl_specialists
from .tabicl_recompute import activation_context


def validate(spec):
    v2, _ = tabicl_specialists.loss_modes(spec)
    if "table_batch_columns" in spec:
        limit = spec["table_batch_columns"]
        if not v2 or type(limit) is not int or limit <= 0:
            raise ValueError("table batching requires v2 losses and a positive column budget")


def objective(pred, targets, task, *, separate=False):
    loss = model.tabicl_loss(pred, targets)
    # Balance the two losses when a backbone serves both tasks.
    return loss / 999 if task == "shared" and not separate and not pred.classes else loss


def microbatches(entries, train, read, spec):
    limit = spec.get("table_batch_columns")
    groups = {}
    widths = {}
    for position, (i, predictor, divisor) in enumerate(entries):
        x, y = read(train[i])
        view, targets = nominal.training_view(x, y, i, spec)
        item = position, view, targets
        if limit is None:
            yield predictor, divisor, [item]
            continue
        key = predictor, divisor
        group = groups.setdefault(key, [])
        width = len(view.features)
        if group and widths[key] + width > limit:
            yield predictor, divisor, group
            groups[key] = []
            widths[key] = 0
        groups[key].append(item)
        widths[key] = widths.get(key, 0) + width
    for (predictor, divisor), group in groups.items():
        yield predictor, divisor, group


def accumulate(net, train, step, read, spec, device):
    entries = tabicl_specialists.batches(net, train, step, spec["batch"])
    v2, separate = tabicl_specialists.loss_modes(spec)
    results = [None] * len(entries)
    for predictor, divisor, group in microbatches(entries, train, read, spec):
        views = [x for _, x, _ in group]
        width = max(len(x.features) for x in views)
        with activation_context(predictor, spec, width):
            with (
                torch.autocast(torch.device(device).type, dtype=torch.bfloat16)
                if spec.get("precision") == "bf16"
                else nullcontext()
            ):
                if "table_batch_columns" in spec:
                    predictions = predictor.forward_tables(views)
                    parts = torch.stack(
                        [
                            tabicl_specialists.v2_loss(pred, y)
                            for pred, (_, _, y) in zip(predictions, group, strict=True)
                        ]
                    )
                    loss = parts.sum()
                else:
                    pred = predictor(views[0])
                    y = group[0][2]
                    loss = (
                        tabicl_specialists.v2_loss(pred, y)
                        if v2
                        else objective(pred, y, spec["task"], separate=separate)
                    )
                    parts = loss.reshape(1)
            # Normalize over the whole task in the update, not this memory-limited group.
            (loss / divisor).backward()
        for value, (position, x, _) in zip(parts.detach().tolist(), group, strict=True):
            if separate and not x.classes:
                value /= 999
            key = "cross_entropy" if x.classes else "pinball_per_quantile"
            reported = value / 999 if spec["task"] == "regression" else value
            results[position] = (key, value, reported)
    return results
