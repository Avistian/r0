"""Accelerator qualification, separate from the paired training checkpoints."""

import gc
import math
import time
from contextlib import contextmanager
from decimal import Decimal

import torch
from graph_supply import step_training

from . import budget, compute, frozen, train

HEIGHTS = (4096, 10240)


@contextmanager
def compilation():
    """Keep distinct alignment and specialist graphs bounded inside this worker."""
    from torch._dynamo import config

    torch.compiler.reset()
    try:
        with config.patch(recompile_limit=32):
            yield
    finally:
        torch.compiler.reset()


def horizon(seconds, remaining_usd):
    if set(seconds) != set(train.ARMS) or not all(0 < x < math.inf for x in seconds.values()):
        raise ValueError("missing or invalid architecture timings")
    # Keep one full reservation for interruptions. Allow 350 seconds per
    # container for setup, compilation, periodic snapshots and final export.
    slots = int(Decimal(str(remaining_usd)) // budget.maximum("train")) - 1
    per_cell = slots // (len(train.ARMS) * len(frozen.SCHEDULES))
    capacity = per_cell * (budget.TIMEOUTS["train"] - 350)
    return max((n for n in train.HORIZONS if n * max(seconds.values()) <= capacity), default=0)


def medium_horizon(seconds, remaining_usd):
    """Cost the six paired cells including slower workers and a spare reservation."""
    if set(seconds) != set(train.RETAINED) or not all(0 < x < math.inf for x in seconds.values()):
        raise ValueError("invalid or missing medium survey")
    productive = budget.TIMEOUTS["train"] - 350
    for steps in reversed(train.LONG_STEPS):
        segments = sum(math.ceil(steps * s * 1.15 / productive) for s in seconds.values())
        if (len(frozen.SCHEDULES) * segments + 1) * budget.maximum("train") <= remaining_usd:
            return steps
    return 0


def memory():
    return dict(
        peak_gib=torch.cuda.max_memory_allocated() / 2**30,
        reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
    )


def start():
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    return time.monotonic()


def stop(t0):
    torch.cuda.synchronize()
    return time.monotonic() - t0


def capacity_batch(rows, classification):
    # FLOP and allocation diagnostics only. Never a source of quality checkpoints.
    generator = torch.Generator(device="cuda").manual_seed(35000 + rows)
    x = torch.randn(1, rows, 512, device="cuda", generator=generator)
    y = (
        torch.randint(10, (1, rows), device="cuda", generator=generator)
        if classification
        else torch.randn(1, rows, device="cuda", generator=generator)
    )
    cut = 3 * rows // 4
    return x, y[:, :cut], y[:, cut:]


def advance(run, batch, trace_step, emit):
    if not trace_step:
        return run.update(batch)
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CPU]) as trace:
        values = run.update(batch)
        torch.cuda.synchronize()
    verify_trace(trace, emit, run.recipe)
    return values


def verify_dispatch(run, batch, emit):

    # Do not let previous models, activation checkpoints or inference consume
    # the next arm's fullgraph slots. Inductor's on-disk kernel cache survives.
    torch.compiler.reset()
    emit(stage="compiling", arm=run.recipe.arm)
    t0 = start()
    blocks = run.compile()
    values = run.update(batch)
    emit(stage="first_update", arm=run.recipe.arm, seconds=stop(t0), blocks=blocks, **values)
    advance(run, batch, True, emit)


def verify_operators(method, keys):
    if method in ("original", "scaled"):
        step_training.verify(keys)
    elif method == "muon":
        step_training.verify_attention(keys)
        if (
            "r0::muon-v2-fp32" not in keys
            or "aten::bmm" not in keys
            or any("_fused_adamw_" in key for key in keys)
        ):
            raise ValueError("missing FP32 Muon proof")
    else:
        raise ValueError("unknown optimizer proof")


def verify_trace(trace, emit, recipe):
    records = {
        event.key: event.count
        for event in trace.key_averages()
        if any(
            tag in event.key
            for tag in (
                "attention",
                "CompiledFunction",
                "_fused_adamw_",
                "r0::muon-v2-fp32",
                "aten::bmm",
            )
        )
    }
    emit(stage="dispatch", arm=recipe.arm, method=recipe.method, operators=records)
    verify_operators(recipe.method, records)


def allocation(run, rows, classification, emit):
    recipe = run.recipe
    x, y, labels = capacity_batch(rows, classification)
    item = [(x, y, labels)]
    flops = compute.forward(recipe.profile, recipe.arm, rows, 512, y.size(1), classification)
    run.net.train()
    run.update(item)
    t0 = start()
    for _ in range(3):
        value = run.update(item)
    seconds = stop(t0) / 3
    usage = memory()
    run.optim.zero_grad(set_to_none=True)
    run.net.eval()
    with torch.inference_mode():
        if not run.predict(x, y).isfinite().all():
            raise ValueError("nonfinite evaluation")
        t0 = start()
        for _ in range(3):
            run.predict(x, y)
        inference = stop(t0) / 3
        inference_peak = memory()["peak_gib"]
    run.net.train()
    emit(
        stage="capacity",
        arm=recipe.arm,
        rows=rows,
        features=512,
        classification=classification,
        context=y.size(1),
        training_s=seconds,
        inference_s=inference,
        inference_peak_gib=inference_peak,
        mfu=compute.rate(flops, seconds),
        forward_flops=flops,
        **value,
        **usage,
    )


def timing(run, stream, emit):
    # Restart the optimizer and weights for this timing-only prefix. Do not retain updates.
    verify_dispatch(run, stream.batch(1), emit)
    for i in range(1, 13):
        run.update(stream.batch(i))
    t0 = start()
    flops = 0
    for i in range(13, 77):
        batch = stream.batch(i)
        value = run.update(batch)
        flops += batch_flops(run.recipe, batch)
    elapsed = stop(t0)
    emit(
        stage="timing",
        arm=run.recipe.arm,
        seconds_per_update=elapsed / 64,
        tables_per_second=64 * frozen.BATCH / elapsed,
        mfu=compute.rate(flops, elapsed),
        **memory(),
        **value,
    )
    return elapsed / 64


def batch_flops(recipe, batch):
    return sum(
        compute.forward(
            recipe.profile, recipe.arm, x.size(1), x.size(2), y.size(1), y.dtype == torch.int64
        )
        for x, y, _ in batch
    )


def release():
    gc.collect()
    torch.cuda.empty_cache()


def survey(profile, folder, emit, method="original"):
    seed = min(frozen.SCHEDULES)
    steps = 10000 if method == "original" or profile == "medium" else train.RETRY_STEPS
    for arm in train.arms(profile):
        recipe = train.Recipe(arm, seed, profile, steps, method)
        run = train.Run(recipe, "cuda")
        emit(
            stage="capacity_start",
            arm=arm,
            parameters={
                t: sum(p.numel() for p in getattr(run.net, t).parameters())
                for t in train.tasks.TASKS
            },
        )
        verify_dispatch(run, [capacity_batch(1024, True)], emit)
        for n in HEIGHTS:
            for cls in (True, False):
                try:
                    allocation(run, n, cls, emit)
                except torch.cuda.OutOfMemoryError:
                    emit(stage="oom", rows=n, arm=arm, classification=cls, **memory())
                    run.optim.zero_grad(set_to_none=True)
            release()
        del run
        release()
    emit(stage="loading", manifest=frozen.MANIFEST)
    stream = frozen.Stream(folder, seed, "cuda")
    for arm in train.arms(profile):
        run = train.Run(train.Recipe(arm, seed, profile, steps, method), "cuda")
        timing(run, stream, emit)
        del run
        release()
