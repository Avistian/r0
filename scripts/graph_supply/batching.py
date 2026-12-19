"""A matched physical batch-size sweep, using four distinct screened binary tasks."""

import gc
from dataclasses import asdict

import torch

from . import a100, learner, plan

HEIGHTS = {"batch4": 4096, "batch25": 25000, "batch60": 60000}


def requests(phase):
    # Fixed addresses from the full-width profile. Each case sees the same four tables.
    rows = HEIGHTS[phase]
    examples = {
        4096: (
            (5, "typed", 1000100005),
            (42, "typed", 1000100040),
            (40, "native", 1000100038),
            (103, "nine-wide", 1000100097),
        ),
        25000: (
            (29, "typed", 1000130029),
            (18, "history", 1000130018),
            (26, "typed", 1000130026),
            (27, "typed", 1000130027),
        ),
        60000: (
            (16, "typed", 1000140016),
            (26, "typed", 1000140026),
            (18, "history", 1000140018),
            (6, "typed", 1000140006),
        ),
    }
    return tuple(plan.Job(i, group, 2, rows, key) for i, group, key in examples[rows])


def cases(phase):
    rows = HEIGHTS[phase]
    # Keep total simultaneous columns and total simultaneous rows constant
    # across batches. Sweep the no-checkpoint alternative only at stage one.
    tile = {4096: 128, 25000: 32, 60000: 8}[rows]
    result = []
    for checkpoint in (True, False) if rows == 4096 else (True,):
        for size in (1, 2, 4):
            name = "recompute" if checkpoint else "retain"
            result.append(
                a100.Case(
                    f"{rows}-{name}-b{size}",
                    tile // size if checkpoint else None,
                    1024 * 516,
                    rows=rows,
                    steps=(16 if rows == 4096 else 8) // size,
                    warmup=1 if rows == 60000 else 2,
                    tiled=True,
                    packed=True,
                    pooled=True,
                    batch_size=size,
                )
            )
    return tuple(result)


def split(pool, size):
    if type(size) is not int or size < 1 or len(pool.values) % size:
        raise ValueError("incomplete table batch")
    return tuple(
        learner.Tensors(*parts)
        for parts in zip(
            pool.values.split(size), pool.support.split(size), pool.labels.split(size), strict=True
        )
    )


def inputs(phase, device, emit):
    tasks = requests(phase)
    items = [a100.prepare(job, device, emit) for job in tasks]
    return learner.Tensors(
        *(torch.cat([getattr(b, key) for b in items]) for key in ("values", "support", "labels"))
    )


def run(phase, device, emit):
    pool = inputs(phase, device, emit)
    for case in cases(phase):
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        batches = split(pool, case.batch_size)
        info = dict(section="batch_size", **asdict(case))
        info["classification_head"] = info.pop("classification")
        print(f"stage=batch case={case.name} start", flush=True)
        try:
            result = a100.trial(case, batches, device, emit)
        except torch.cuda.OutOfMemoryError as exc:
            emit(dict(status="oom", reason=str(exc)[:800], **info, **a100.memory()))
            print(f"stage=batch case={case.name} status=oom", flush=True)
            continue
        emit(dict(status="complete", **info, **result))
        print(
            f"stage=batch case={case.name} mfu={result['mfu']:.5f} "
            f"tables_per_second={result['tables_per_second']:.3f} "
            f"peak_gib={result['peak_gib']:.2f}",
            flush=True,
        )
