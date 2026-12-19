"""Measure storage precision on identical full inputs before either optimizer advances."""

from dataclasses import replace

import torch

from . import learner


def _backward(trainer, batch, schedule):
    with torch.autocast(trainer.device.type, dtype=torch.bfloat16):
        raw = trainer.net.forward_prepared_tables(batch.values, batch.support, schedule=schedule)
    objective = learner.loss(raw, batch.labels)
    derivatives = torch.autograd.grad(objective, tuple(trainer.net.parameters()))
    flat = torch.cat([v.flatten() for v in derivatives])
    if any(v.dtype != torch.float32 or not torch.isfinite(v).all() for v in (raw, objective, flat)):
        raise ValueError("invalid predictions, loss or gradients in storage probe")
    return raw.detach(), float(objective.detach()), flat


def _relative(value, reference):
    norm = float(torch.linalg.vector_norm(reference))
    if not norm:
        raise ValueError("zero norm in storage baseline")
    return float(torch.linalg.vector_norm(value - reference)) / norm


def compare(trainer, batch, schedule):
    """Report all gradients prior to clipping. Leave the optimizer and .grad fields alone."""
    if not schedule.bf16_grid:
        raise ValueError("comparison requires BF16 storage")
    before, initial, baseline = _backward(trainer, batch, replace(schedule, bf16_grid=False))
    seen = set()

    def observe(module, args):
        seen.add(args[0].dtype)

    layers = (trainer.net.column[0], trainer.net.row[0], trainer.net.row[0].ff[1])
    handles = [m.register_forward_pre_hook(observe) for m in layers]
    try:
        after, final, gradients = _backward(trainer, batch, schedule)
    finally:
        for hook in handles:
            hook.remove()
    if seen != {torch.bfloat16}:
        raise ValueError("did not observe BF16 storage at the measured layers")
    return dict(
        grid_dtype=str(torch.bfloat16),
        elements=gradients.numel(),
        initial_loss=initial,
        bf16_loss=final,
        relative_predictions=_relative(after, before),
        relative_gradients=_relative(gradients, baseline),
    )
