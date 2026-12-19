"""Calibrate the compute-only price of variable microbatches without padding.

These are random resident input tensors with independent labels, never an
admission, accuracy or input-pipeline test. Every step runs the full learner.
"""

import gc
import time

import torch

from . import a100, demand, learner

# Approximate conditional means for log-uniform bins, away from kernel-aligned
# powers of two. Charge the exact integer size law separately in the forecast.
WIDTHS = (4, 12, 24, 46, 93, 185, 370)
SHORT = (92, 185, 369, 739, 1477, 2955)
LONG = (5909, 11819, 20374, 35516, 52718)


def case(rows, width, classification, *, divisor=1):
    limit = min(256, 45000 // rows, 1_800_000 // (rows * width))
    size = max(1, limit // divisor)
    tiled = rows * width > 2_100_000
    token_limit = 1_000_000 if tiled else 2_500_000
    tile = max(1, 1_000_000 // rows) if tiled else None
    return a100.Case(
        f"{rows}x{width}-{'class' if classification else 'reg'}-{size}",
        tile,
        token_limit,
        rows=rows,
        classification=classification,
        width=width,
        batch_size=size,
        tiled=True,
        packed=True,
        pooled=True,
        bf16_grid=True,
        warmup=1,
        steps=4 if rows <= 4096 else 2,
    )


def cases(phase):
    if phase == "coverage":
        retries = [case(92, f, head, divisor=2) for head in (True, False) for f in (93, 185, 370)]
        return retries + cases("lengths")
    heights = {"sizes": SHORT, "lengths": LONG}[phase]
    return [case(n, f, head) for head in (True, False) for n in heights for f in WIDTHS]


def inputs(c, device):
    rng = torch.Generator(device=device).manual_seed(41002 + 1000 * c.rows + c.width)

    def target(n):
        shape = (c.batch_size, n)
        if c.classification:
            return torch.randint(0, 2, shape, generator=rng, device=device)
        return torch.randn(shape, generator=rng, device=device)

    context = demand.context_size(c.rows)
    x = torch.randn((c.batch_size, c.rows, c.width), generator=rng, device=device)
    return learner.Tensors(x, target(context), target(c.rows - context))


def measure(c, device, emit):
    trainer = learner.Training(c.classification, device=device)
    batch = inputs(c, device)
    options = a100.settings(c)
    start = time.monotonic()
    initial = a100.warm(trainer, batch, options, 1)
    torch.cuda.synchronize()
    emit(
        dict(
            section="warmup",
            name=c.name,
            step=1,
            seconds=time.monotonic() - start,
            **a100.memory(),
            **initial,
        )
    )
    torch.cuda.reset_peak_memory_stats()
    measured = []
    start = time.monotonic()
    for step in range(2, c.steps + 2):
        tick = time.monotonic()
        update = trainer.update(batch, step=step, **options)
        torch.cuda.synchronize()
        measured.append(dict(step=step, seconds=time.monotonic() - tick, **update))
    elapsed = time.monotonic() - start
    stats = learner.rates(
        measured, rows=c.rows, features=c.width, elapsed=elapsed, wait=0, pooled=True
    )
    del stats["wait_passed"]
    return dict(status="complete", updates=measured, **stats, **a100.memory())


def run(phase, device, emit):
    for c in cases(phase):
        torch.cuda.reset_peak_memory_stats()
        try:
            stats = measure(c, device, emit)
        except torch.cuda.OutOfMemoryError:
            stats = dict(status="oom", **a100.memory())
        emit(
            dict(
                section="shape",
                name=c.name,
                rows=c.rows,
                features=c.width,
                batch_size=c.batch_size,
                **stats,
            )
        )
        print(
            f"stage=shape case={c.name} status={stats['status']} "
            f"tables_s={stats.get('tables_per_second', 0):.2f} "
            f"mfu={stats.get('mfu', 0):.4f} peak_gib={stats['peak_gib']:.2f}",
            flush=True,
        )
        gc.collect()
        torch.cuda.empty_cache()
