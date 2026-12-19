"""Bounded comparisons of proposed continuous Stage A size distributions."""

import gc
import time
from dataclasses import asdict, replace

import torch

from . import (
    a100,
    law_sweep,
    learner,
    plan,
    regional,
    step_schedule,
    step_sweep,
    step_training,
    variable,
)


def trials():
    """Repeat the measured shape inventory before evaluating two independent seeds."""
    control = law_sweep.workload()
    return (
        control,
        control,
        *(
            replace(control, recipe=label, seed=seed)
            for seed in (36741, 36742)
            for label in ("C", "D")
        ),
    )


def measure_pair(device, emit):
    job = plan.Job(8370, "typed", 9, 4096, 1010116515)
    pair = regional.full_pair(job, device, emit)
    if pair is None:
        return
    engine = learner.Training(True, device=device, optimizer="adamw")
    print("stage=checkpoint compiling repeated row blocks", flush=True)
    step_training.compile_rows(engine.net)
    regional.paired_checkpoint(engine, pair, emit)


def run(emit):
    from . import gpu_budget

    began = time.monotonic()
    stop = began + gpu_budget.resources("candidate")["timeout"] - 75
    verify_refusal(emit)
    device = a100.setup(emit, optimizer="adamw-fused")
    with step_training.flash():
        measure_pair(device, emit)
        gc.collect()
        torch.cuda.empty_cache()
        models = {}
        warm = replace(step_schedule.select(313, 36), batch=4)
        for head in (True, False):
            net = learner.Training(head, device=device, optimizer="adamw")
            models[head] = net
            step_training.proof(net, step_sweep._resident(warm, head, device), warm.options(), emit)
        counts = {True: 2, False: 2}
        emit(dict(section="cold", seconds=time.monotonic() - began))
        for trial, case in enumerate(trials(), 1):
            if time.monotonic() > stop - 160:
                emit(dict(section="trial-skip", trial=trial, reason="time limit"))
                break

            def record(row, index=trial):
                emit(dict(row, trial=index))

            record(dict(section="case", schedule=variable.VERSION, **asdict(case)))
            print(f"stage=trial id={trial} recipe={case.recipe} seed={case.seed}", flush=True)
            regional.measure_series(
                models, device, case.series(), counts, record, phase="candidate"
            )


def paired_alias(job):
    """Diagnose the rejected input on the same host as its fresh baseline."""
    import numpy as np

    from . import graph, parity, source

    q = graph.Request(job.address, job.rows, plan.levels(job), job.classes)
    first, old_error = parity._sample(q, True)
    second, new_error = parity._sample(q, False)
    if first is None or second is None:
        return dict(before_refused=old_error, after_refused=new_error, passed=False)
    n = q.fit_rows

    def screen(values):
        x, y = values
        return dict(
            reason=source.alias(x[:n], y[:n], q.levels, job.classes),
            copies=np.flatnonzero((x[:n] == y[:n, None]).all(axis=0)).tolist(),
        )

    before, after = screen(first), screen(second)
    original = parity._oob(q, *first, parity.gate)[1]
    from . import forest

    optimized = parity._oob(q, *second, forest.gate)[1]
    comparison = parity.compare(
        *first, *second, q.classes, original == "accepted", optimized == "accepted"
    )
    comparison["passed"] = comparison["passed"] and before == after
    return dict(before=before, after=after, **comparison)


def verify_refusal(emit):
    from . import measure

    if torch.cuda.is_initialized():
        raise ValueError("the reference isolate must precede device setup")
    job = plan.Job(5053, "typed", 2, 4096, 1010109767)
    print(f"stage=verification comparing admission address={job.address}", flush=True)
    (pair,) = measure.isolate(paired_alias, [job], memory=8192, timeout=140)
    _, r = pair
    emit(dict(section="admission", **asdict(job), **r))
    print(
        f"stage=verification outcome={r['status']} passed={r.get('passed')} "
        f"before={r.get('before')} after={r.get('after')}",
        flush=True,
    )
