"""Evaluate the true-shape workload with no generator wait before paying for live inputs."""

import math
import time
from dataclasses import asdict, replace

import torch

from . import (
    a100,
    demand,
    learner,
    step_schedule,
    step_sweep,
    step_training,
    strata,
    variable,
    variable_pool,
)


def workload():
    return variable_pool.configuration("packed24")


def schedule(group):
    n, f, b = group.rows, group.width, len(group.slots)
    if not 1 <= b <= variable.calibrated_capacity(n, f):
        raise ValueError("outside measured capacity")
    return step_schedule.Plan(n, f, b, f, min(65535, n * b), False)


def measure(groups, trial, emit):
    if not groups:
        raise ValueError("empty inventory")
    work = elapsed = tables = fits = 0
    peak = 0.0
    for i, group in enumerate(groups, 1):
        p = schedule(group)
        head = bool(strata.role(group.slots[0])[1])
        try:
            r = trial(p, head, i)
        except torch.cuda.OutOfMemoryError as exc:
            emit(
                dict(
                    section="shape-failure",
                    step=i,
                    classification=head,
                    reason=str(exc)[:480],
                    **asdict(p),
                )
            )
            raise
        if (
            r["count"] != p.batch
            or r["classification"] is not head
            or not 0 < r["seconds"] < math.inf
        ):
            raise ValueError("incorrect measured group")
        flops = (
            3
            * p.batch
            * demand.forward_flops(p.rows, p.width, demand.context_size(p.rows), head, pooled=True)
        )
        tables += p.batch
        work += flops
        fits += int(65 <= r["peak_gib"] <= 72)
        peak = max(peak, r["peak_gib"])
        elapsed += r["seconds"]
        mfu = flops / (r["seconds"] * demand.PEAK)
        emit(dict(section="shape-update", step=i, flops=flops, mfu=mfu, **asdict(p), **r))
        print(
            f"stage=training step={i}/{len(groups)} tables={tables} rows={p.rows} width={p.width} "
            f"batch={p.batch} loss={r['loss']:.5f} grad_norm={r['grad_norm']:.4f} "
            f"peak_gib={r['peak_gib']:.2f} mfu={mfu:.5f} tables_s={tables / elapsed:.2f}",
            flush=True,
        )
    return dict(
        seconds=elapsed,
        tables=tables,
        steps=len(groups),
        flops=work,
        mfu=work / (demand.PEAK * elapsed),
        tables_s=tables / elapsed,
        fits=fits,
        peak_gib=peak,
    )


def run(phase, device, emit):
    began = time.monotonic()
    models = {}
    warm = replace(step_schedule.select(313, 36), batch=4)
    for cls in (True, False):
        trainer = learner.Training(cls, device=device, optimizer="adamw")
        models[cls] = trainer
        step_training.proof(trainer, step_sweep._resident(warm, cls, device), warm.options(), emit)
    case = workload()
    emit(dict(section="case", schedule=variable.VERSION, **asdict(case)))
    groups = case.series()
    counts = {True: 2, False: 2}

    def update(plan, head, i):
        trainer = models[head]
        trainer.optimizer.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats()
        batch = step_sweep._resident(plan, head, device)
        torch.cuda.synchronize()
        counts[head] += 1
        start = time.monotonic()
        result = trainer.update(batch, step=counts[head], **plan.options())
        torch.cuda.synchronize()
        return dict(**result, seconds=time.monotonic() - start, **a100.memory())

    with step_training.flash():
        emit(dict(section="cold", seconds=time.monotonic() - began))
        start = time.monotonic()
        result = measure(groups, update, emit)
        emit(dict(section="law", phase=phase, wall_s=time.monotonic() - start, **result))
        print(
            f"stage=verification tables_s={result['tables_s']:.3f} "
            f"mfu={result['mfu']:.5f} seconds={result['seconds']:.3f}",
            flush=True,
        )

        # Profile after the timed interval so tracing never affects the rates.
        for n, f in ((1024, 64), (4096, 512)):
            plan = step_schedule.select(n, f)
            batch = step_sweep._resident(plan, True, device)
            trainer = models[True]
            options = plan.options()
            trainer.update(batch, step=counts[True] + 1, **options)
            torch.cuda.synchronize()
            report = a100.profile_update(trainer, batch, options)
            emit(dict(section="law-profile", rows=n, width=f, batch=plan.batch, **report))
