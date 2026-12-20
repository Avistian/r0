"""Direct CUDA timing, selective activation storage, and a repeated true-shape sweep."""

import gc
import time
from dataclasses import asdict, replace

import torch

from . import (
    a100,
    attention,
    demand,
    law_sweep,
    learner,
    plan,
    precision,
    step_schedule,
    step_sweep,
    step_training,
    variable,
)


def calls(n, f):
    """Calls per single table in the paper specialist with a pooled last row layer."""
    c = demand.context_size(n)
    return {
        "summarize": (3, (f, 128, c, 16)),
        "broadcast": (3, (f, n, 128, 16)),
        "row": (2, (n, f + 4, f + 4, 16)),
        "pool": (1, (n, 4, f + 4, 16)),
        "context": (12, (1, n, c, 64)),
    }


def budget_s(n, f):
    return 1 / demand.tables_per_second(n, f, 0.30, pooled=True)


def flash_times(device, emit):
    """Isolate SDPA forward + backward. No compiler hooks or CUPTI dependency."""
    rng = torch.Generator(device=device).manual_seed(7164)
    for name, (calls_per_table, shape) in calls(4096, 512).items():
        data = attention.inputs(shape, rng, device=device, dtype=torch.bfloat16)
        with step_training.flash():
            for _ in range(3):
                attention.step(data)
            torch.cuda.synchronize()
            timings = []
            for _ in range(12):
                before, after = (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
                before.record()
                attention.step(data)
                after.record()
                timings.append((before, after))
            torch.cuda.synchronize()
            times = [start.elapsed_time(end) / 1000 for start, end in timings]
        print(
            f"stage=attention case={name} calls={calls_per_table} "
            f"mean_ms={sum(times) * 1000 / len(times):.3f}",
            flush=True,
        )
        emit(
            dict(
                section="flash-clock", case=name, shape=shape, calls=calls_per_table, times_s=times
            )
        )
        del data
    torch.cuda.empty_cache()


def input_check(emit):
    """Replay the retained quadratic allocation outlier before initializing CUDA."""
    from . import measure, scheduled

    if torch.cuda.is_initialized():
        raise ValueError("the reference isolate must precede device setup")
    job = plan.Job(8370, "typed", 9, 4096, 1010116515)
    print(f"stage=verification checking resident input {job.address}", flush=True)
    (pair,) = measure.isolate(scheduled.paired, [job], workers=1, timeout=160, memory=16384)
    _, row = pair
    emit(dict(section="capacity", **asdict(job), **row))
    print(
        f"stage=verification reference={row['status']} passed={row.get('passed')} "
        f"peak_kib={row['peak_kib']}",
        flush=True,
    )
    return job


def full_pair(job, device, emit):
    other = plan.Job(5, "typed", 2, 4096, 1000100005)
    batches = [a100.prepare(t, device, emit, required=False) for t in (job, other)]
    if any(t is None for t in batches):
        emit(dict(section="paired-checkpoint", rows=4096, width=512, batch=2, status="refused"))
        print("stage=checkpoint batch=2 status=refused", flush=True)
        return None
    return learner.Tensors(
        *(torch.cat([getattr(t, k) for t in batches]) for k in ("values", "support", "labels"))
    )


def _observe(model, batch, p):
    torch.cuda.reset_peak_memory_stats()
    raw, loss, grad = precision._backward(model, batch, p)
    torch.cuda.synchronize()
    return raw, loss, grad, a100.memory()["peak_gib"]


def _check(before, after):
    return dict(
        loss_ref=before[1],
        loss_test=after[1],
        relative_predictions=precision._relative(after[0], before[0]),
        relative_gradients=precision._relative(after[2], before[2]),
        peak_ref=before[3],
        peak_test=after[3],
    )


def _joined(model, pair, p):
    def single(i):
        return learner.Tensors(
            pair.values[i : i + 1], pair.support[i : i + 1], pair.labels[i : i + 1]
        )

    first, second = (_observe(model, single(i), p) for i in range(2))
    return (
        torch.cat([first[0], second[0]]),
        (first[1] + second[1]) * 0.5,
        (first[2] + second[2]) * 0.5,
        max(first[3], second[3]),
    )


def paired_checkpoint(model, pair, emit):
    # Compare one two-table update with the two per-table gradients on the
    # identical model and actual screened inputs. Keep clipping out of this check.
    p = step_schedule.select(4096, 512).options()["schedule"]
    base = _joined(model, pair, p)
    schedule = replace(p, rows=8192, checkpoint_first=True)
    stats = dict(section="paired-checkpoint", rows=4096, width=512, batch=2)
    try:
        candidate = _observe(model, pair, schedule)
        comparison = _check(base, candidate)
        del candidate, base
        opts = dict(schedule=schedule)
        for i in range(2):
            model.update(pair, step=1 + i, **opts)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        metrics = [model.update(pair, step=3 + i, **opts) for i in range(6)]
        torch.cuda.synchronize()
        dt = time.monotonic() - start
        summary = learner.rates(metrics, rows=4096, features=512, elapsed=dt, wait=0, pooled=True)
        del summary["wait_passed"]
        emit(
            dict(
                **stats,
                status="complete",
                updates=metrics,
                **comparison,
                **summary,
                **a100.memory(),
            )
        )
        print(
            f"stage=checkpoint batch=2 peak_gib={a100.memory()['peak_gib']:.2f} "
            f"mfu={summary['mfu']:.5f}",
            flush=True,
        )
    except torch.cuda.OutOfMemoryError as exc:
        emit(dict(**stats, status="oom", reason=str(exc)[:480], **a100.memory()))
        print("stage=checkpoint batch=2 status=oom", flush=True)


def compile_regions(net, *, backend="inductor"):
    """Compile the cell grid. Leave the 12 context blocks outside this region."""
    blocks = (*net.column, *net.row)
    for block in blocks:
        block.compile(backend=backend, fullgraph=True, dynamic=True)
    return len(blocks)


def _models(device, emit):
    models = {}
    warm = replace(step_schedule.select(313, 36), batch=4)

    def prime(head):
        net = learner.Training(head, device=device, optimizer="adamw")
        models[head] = net
        batch = step_sweep._resident(warm, head, device)
        opts = warm.options()
        before = _observe(net, batch, opts["schedule"])

        def compile_grid(model):
            count = compile_regions(model)
            after = _observe(net, batch, opts["schedule"])
            change = _check(before, after)
            emit(dict(section="compiled-precision", classification=head, **change))
            return count

        step_training.proof(net, batch, opts, emit, compile_fn=compile_grid, trace_device=True)

    for head in (True, False):
        prime(head)
    return models


def measure_series(models, device, groups, counts, emit, *, phase="regional"):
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

    start = time.monotonic()
    result = law_sweep.measure(groups, update, emit)
    emit(dict(section="law", phase=phase, wall_s=time.monotonic() - start, **result))
    print(
        f"stage=verification tables_s={result['tables_s']:.3f} "
        f"mfu={result['mfu']:.5f} seconds={result['seconds']:.3f}",
        flush=True,
    )
    return result["seconds"]


def run(emit):
    from . import gpu_budget

    start = time.monotonic()
    deadline = start + gpu_budget.resources("regional")["timeout"] - 85
    job = input_check(emit)
    device = a100.setup(emit, optimizer=gpu_budget.optimizer("regional"))
    flash_times(device, emit)
    with step_training.flash():
        models = _models(device, emit)
        case = law_sweep.workload()
        emit(dict(section="case", schedule=variable.VERSION, **asdict(case)))
        groups = case.series()
        counts = {True: 2, False: 2}
        emit(dict(section="cold", seconds=time.monotonic() - start))
        first = measure_series(models, device, groups, counts, emit)
        if deadline - time.monotonic() > 1.4 * first + 100:

            def repeat(row):
                emit(dict(row, section="repeat-" + row["section"]))

            measure_series(models, device, groups, counts, repeat)
        else:
            emit(dict(section="repeat-skip", reason="insufficient time for a complete second pass"))
        # Profiling and the separate B2 test cannot affect the earlier clocks.
        trainer = models[True]
        for n, f in ((1024, 64), (4096, 512)):
            p = step_schedule.select(n, f)
            batch = step_sweep._resident(p, True, device)
            counts[True] += 1
            trainer.update(batch, step=counts[True], **p.options())
            torch.cuda.synchronize()
            report = a100.profile_update(trainer, batch, p.options(), step=counts[True] + 1)
            counts[True] += 1
            emit(dict(section="law-profile", rows=n, width=f, batch=p.batch, **report))
        del batch, trainer, models
        gc.collect()
        torch.cuda.empty_cache()
        pair = full_pair(job, device, emit)
        if pair is None:
            return
        model = learner.Training(True, device=device, optimizer="adamw")
        compile_regions(model.net)
        paired_checkpoint(model, pair, emit)
