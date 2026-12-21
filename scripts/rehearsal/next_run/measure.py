"""Synthetic medium-model capacity check and a separate two-minute timing interval."""

import gc
import math
import time
from dataclasses import asdict

import torch
from graph_supply import a100, demand, step_schedule, step_sweep, step_training

from rehearsal import plan, worker

from . import packing, schedule

SHAPES = (
    (128, 2),
    (257, 19),
    (512, 16),
    (1024, 64),
    (2000, 32),
    (1531, 117),
    (4096, 256),
    (4096, 512),
    (10000, 512),
    (25000, 13),
    (25000, 512),
    (52717, 11),
    (60000, 4),
    (60000, 512),
)
DURATION = 120


def cases():
    for n, f in SHAPES:
        for cls in (True, False):
            yield packing.select(n, f), cls


def identity(p, cls):
    return dict(**asdict(p), classification=cls)


def metrics(p, cls, actual, seconds, peak):
    if not (0 < seconds < math.inf and 0 < peak < math.inf):
        raise ValueError("invalid calibration interval")
    flops = 3 * demand.batch_forward_flops(
        p.rows, p.width, demand.context_size(p.rows), cls, p.batch, actual, profile=plan.PROFILE
    )
    return dict(
        seconds=seconds,
        flops=flops,
        mfu=flops / seconds / demand.PEAK,
        tables_per_second=p.batch / seconds,
        fill=step_schedule.LOW <= peak <= step_schedule.HIGH,
        safe=peak <= step_schedule.HIGH,
    )


def checked(rows):
    if len(rows) != len(SHAPES) * 2:
        raise ValueError("incomplete qualification")
    for row, (shape, head) in zip(rows, cases(), strict=True):
        if any(row.get(k) != v for k, v in identity(shape, head).items()):
            raise ValueError("incomplete qualification coverage")
        if (
            row["status"] != "complete"
            or not 0 < row["peak_gib"] <= step_schedule.HIGH
            or not 0 < row["seconds"] < math.inf
        ):
            raise ValueError("unsafe capacity trial")
    return True


def _trial(model, p, cls, *, update=None):
    """Compare one actual forward and backward. OOM is recoverable only before any update."""
    model.optimizer.zero_grad(set_to_none=True)
    data = step_sweep._resident(p, cls, model.device)
    options = p.options()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    began = time.monotonic()
    if update is None:
        loss = model.objective(data, **options)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            model.net.parameters(), model.clip, error_if_nonfinite=True
        )
        result = dict(loss=float(loss.detach()), grad_norm=float(norm))
    else:
        result = model.update(data, step=update, **options)
        if result["count"] != p.batch or result["classification"] != cls:
            raise ValueError("wrong synthetic update")
        result = {k: result[k] for k in ("loss", "grad_norm")}
    torch.cuda.synchronize()
    elapsed = time.monotonic() - began
    stats = a100.memory()
    if not math.isfinite(result["loss"]):
        raise ValueError("nonfinite capacity probe")
    return dict(
        status="complete",
        **stats,
        **metrics(p, cls, options["schedule"], elapsed, stats["peak_gib"]),
        **result,
    )


def _qualify(windows, emit):
    rows = []
    for shape, head in cases():
        model = windows[head].trainer
        record = dict(section="qualification", predicted=shape.peak_gib, **identity(shape, head))
        try:
            result = _trial(model, shape, head)
        except torch.cuda.OutOfMemoryError as exc:
            result = dict(status="oom", detail=str(exc)[:280], **a100.memory())
        model.optimizer.zero_grad(set_to_none=True)
        if result["status"] == "oom":
            gc.collect()
        torch.cuda.empty_cache()
        row = dict(**record, **result)
        emit(row)
        rows.append(row)
    checked(rows)


def run(emit, *, sweep):
    from torch._dynamo import config

    device = a100.setup(lambda note: emit(dict(note, profile=plan.PROFILE)))
    windows = {cls: schedule.create("A", cls, 100000, device=device) for cls in (True, False)}
    # Dummy labels let us test numerical execution, never learning or generator admission.
    with step_training.flash(), config.patch(recompile_limit=32):
        notes = []
        worker.warm(windows, None, device, notes, boundary=False)
        for note in notes:
            emit(note)
        _qualify(windows, emit)
        if not sweep:
            return
        start = time.monotonic()
        seconds = work = steps = tables = 0
        clocks = {False: 0, True: 0}
        while time.monotonic() - start < DURATION:
            for shape, head in cases():
                clocks[head] += shape.batch
                record = _trial(windows[head].trainer, shape, head, update=clocks[head])
                emit(dict(section="step", **identity(shape, head), **record))
                if not record["safe"]:
                    raise ValueError("peak above 72 GiB during timed updates")
                work += record["flops"]
                seconds += record["seconds"]
                tables += shape.batch
                steps += 1
                if time.monotonic() - start >= DURATION and steps >= 2 * len(SHAPES):
                    break
        wall = time.monotonic() - start
        emit(
            dict(
                section="sweep",
                seconds=wall,
                model_s=seconds,
                flops=work,
                tables=tables,
                steps=steps,
                mfu=work / wall / demand.PEAK,
                compute_mfu=work / seconds / demand.PEAK,
            )
        )


def checked_timing(records):
    """Reconstruct the work numerator and both denominators from the timed steps."""
    rows = [r for r in records if r["section"] in ("step", "sweep")]
    shapes = list(cases())
    if not rows or rows[-1]["section"] != "sweep" or len(rows) <= len(shapes):
        raise ValueError("incomplete timed sweep")
    end = rows.pop()
    work = seconds = tables = 0
    for i, row in enumerate(rows):
        p, head = shapes[i % len(shapes)]
        if row["section"] != "step":
            raise ValueError("unexpected timed section")
        expected = metrics(p, head, p.options()["schedule"], row["seconds"], row["peak_gib"])
        if (
            row["status"] != "complete"
            or not expected["safe"]
            or not all(math.isfinite(row[k]) for k in ("loss", "grad_norm"))
            or any(row.get(k) != v for k, v in (identity(p, head) | expected).items())
        ):
            raise ValueError("different timed batch")
        work += expected["flops"]
        seconds += row["seconds"]
        tables += p.batch
    wall = end["seconds"]
    if (
        not max(seconds, DURATION) <= wall < math.inf
        or end["steps"] != len(rows)
        or end["model_s"] != seconds
        or end["tables"] != tables
        or end["flops"] != work
        or end["mfu"] != work / wall / demand.PEAK
        or end["compute_mfu"] != work / seconds / demand.PEAK
    ):
        raise ValueError("inconsistent sweep totals")
    return end
