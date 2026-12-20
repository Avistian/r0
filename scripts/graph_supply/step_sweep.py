"""Calibrate peak allocations, then time real optimizer steps over a fixed shape list."""

import gc
import math
import time
from dataclasses import asdict, replace

import torch

from . import a100, demand, learner, sizes, step_schedule, step_training

SECONDS = 120


def shapes():
    # The uneven shapes hold out both axes from the sizing fit.
    return (
        (257, 19),
        (1024, 64),
        (1531, 117),
        (4096, 256),
        (4096, 512),
        (10240, 512),
        (25000, 512),
        (60000, 512),
        (52717, 11),
    )


def calibrate(n, f, classification, trial, emit):
    """Retry only calibration. No label, feature or row is removed to clear an OOM."""
    candidate = step_schedule.select(n, f)
    tried = set()
    eligible = []
    for _ in range(4):
        if candidate in tried:
            break
        tried.add(candidate)
        info = dict(
            section="calibration",
            classification=classification,
            **asdict(candidate),
            predicted_gib=candidate.peak_gib,
        )
        print(
            f"stage=calibration rows={n} width={f} batch={candidate.batch} "
            f"columns={candidate.columns} row_tile={candidate.row_tile}",
            flush=True,
        )
        try:
            row = trial(candidate)
        except torch.cuda.OutOfMemoryError as exc:
            emit(dict(status="oom", reason=str(exc)[:480], **info))
            oom = True
        else:
            oom = False
        if oom:
            gc.collect()
            torch.cuda.empty_cache()
            candidate = candidate.smaller()
            continue
        peak = row["peak_gib"]
        if not math.isfinite(peak) or peak <= 0:
            raise ValueError("invalid calibration peak")
        emit(dict(status="complete", **info, **row))
        print(f"stage=calibration peak_gib={peak:.2f} seconds={row['seconds']:.3f}", flush=True)
        if peak <= step_schedule.HIGH:
            eligible.append((peak, candidate))
        if step_schedule.LOW <= peak <= step_schedule.HIGH:
            break
        candidate = candidate.adjust(peak)
    if not eligible:
        raise RuntimeError(f"no safe calibration at {n} x {f}")
    return max(eligible, key=lambda item: item[0])[1]


def measure(inputs, update, emit, *, clock=time.monotonic, scheduled=False):
    if not inputs:
        raise ValueError("empty sweep")
    step = tables = work = 0
    start = previous = clock()
    while step < len(inputs) or previous - start < SECONDS:
        plan, head = inputs[step % len(inputs)]
        step += 1
        stats = update(step, plan, head)
        if stats["count"] != plan.batch or stats["classification"] is not head:
            raise ValueError("incorrect sweep input")
        n = plan.rows
        if scheduled:
            flops = 3 * demand.batch_forward_flops(
                n, plan.width, demand.context_size(n), head, plan.batch, plan.options()["schedule"]
            )
        else:
            flops = (
                3
                * plan.batch
                * demand.forward_flops(n, plan.width, demand.context_size(n), head, pooled=True)
            )
        work += flops
        tables += plan.batch
        end = clock()
        duration = end - previous
        mfu = flops / (duration * demand.PEAK)
        emit(
            dict(
                section="step",
                step=step,
                seconds=duration,
                flops=flops,
                mfu=mfu,
                **asdict(plan),
                **stats,
            )
        )
        print(
            f"stage=sweep step={step} rows={n} width={plan.width} batch={plan.batch} "
            f"loss={stats['loss']:.5f} grad_norm={stats['grad_norm']:.4f} "
            f"peak_gib={stats['peak_gib']:.2f} mfu={mfu:.5f} seconds={end - start:.3f}",
            flush=True,
        )
        previous = end
    elapsed = previous - start
    return dict(
        seconds=elapsed, steps=step, tables=tables, flops=work, mfu=work / (demand.PEAK * elapsed)
    )


def _resident(plan, cls, device):
    spec = replace(sizes.case(plan.rows, plan.width, cls), batch_size=plan.batch)
    return sizes.inputs(spec, device)


def run(phase, device, emit):
    began = time.monotonic()
    models = {}
    warm = replace(step_schedule.select(313, 36), batch=4)
    for cls in (True, False):
        net = learner.Training(cls, device=device, optimizer="adamw")
        models[cls] = net
        step_training.proof(net, _resident(warm, cls, device), warm.options(), emit)
    counters = {True: 2, False: 2}

    def update(plan, head, batch):
        net = models[head]
        net.optimizer.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats()
        counters[head] += 1
        with step_training.interval(device, device_sync=True) as span:
            result = net.update(batch, step=counters[head], **plan.options())
        return dict(**result, **a100.memory(), **span)

    def trial(plan):
        batch = _resident(plan, cls, device)
        torch.cuda.synchronize()
        start = time.monotonic()
        result = update(plan, cls, batch)
        del result["classification"]
        return dict(**result, seconds=time.monotonic() - start)

    selected = []
    with step_training.flash():
        for i, (n, f) in enumerate(shapes()):
            cls = i % 2 == 0
            plan = calibrate(n, f, cls, trial, emit)
            selected.append((plan, cls))
        # Count compute on already-resident synthetic inputs. Live feeding
        # and memory copies are timed separately on the same model layout.
        tensors = {p: _resident(p, h, device) for p, h in selected}
        torch.cuda.synchronize()
        cold = time.monotonic() - began
        emit(dict(section="cold", seconds=cold))

        def step(i, plan, head):
            return update(plan, head, tensors[plan])

        stats = measure(selected, step, emit)
        emit(dict(section="sweep", recorded_spans=True, phase=phase, **stats))
        print(f"stage=sweep seconds={stats['seconds']:.2f} mfu={stats['mfu']:.5f}", flush=True)
