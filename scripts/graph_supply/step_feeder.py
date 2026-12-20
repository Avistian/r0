"""Fifteen-minute verification of the full-width A100 path across all three stages."""

import subprocess
import sys
import tempfile
import time
from collections import Counter
from contextlib import ExitStack
from dataclasses import asdict, dataclass, replace
from multiprocessing import Pipe
from pathlib import Path

import torch

from . import (
    a100,
    demand,
    equal,
    gpu_budget,
    graph,
    learner,
    live_training,
    pinned,
    reuse,
    stability,
    step_schedule,
    step_sweep,
    step_training,
    strata,
    stream,
)
from .transport import Slots

REQUIRED_SECONDS = 900


@dataclass(frozen=True)
class Trial(live_training.Job):
    batch: int = 1
    stage: str = "A"

    @property
    def target(self):
        return 16 if self.stage == "A" else 8

    @property
    def plan(self):
        return step_schedule.select(self.rows, 512)


@dataclass(frozen=True)
class Measured(Trial):
    measured_lookup: bool = True

    @property
    def plan(self):
        return step_schedule.measured(self.rows, 512)


def cases(phase="feeder"):
    if phase == "gate":
        return (
            Measured(
                4096,
                400,
                13,
                91_100_000,
                pooled=True,
                stratified=True,
                matching=True,
                repeat=True,
                batch=2,
            ),
            Measured(25000, 78, 12, 92_100_000, pooled=True, batch=2, stage="B"),
            Measured(60000, 30, 10, 93_100_000, pooled=True, batch=2, stage="C"),
        )
    if phase != "feeder":
        raise ValueError("unrecognized qualification phase")
    # Separate qualification intervals, with the same head mix and durable
    # receipts as the paced test. Whole batches and independent optimizer clocks.
    return (
        Trial(4096, 400, 21, 91_100_000, pooled=True, stratified=True, matching=True, repeat=True),
        Trial(25000, 78, 16, 92_100_000, pooled=True, batch=2, stage="B"),
        Trial(60000, 30, 12, 93_100_000, pooled=True, batch=2, stage="C"),
    )


def heads(case):
    quotas = strata.quotas(case.count) if case.stratified else stream.quotas(case.count, tall=True)
    split = Counter()
    for key, count in quotas.items():
        split[bool(key[1])] += count
    return split


def gate(parts):
    if len(parts) != 3:
        raise ValueError("all three stages required")
    seconds = sum(r["seconds"] for r in parts)
    work = sum(r["flops"] for r in parts)
    wait = sum(r["wait_s"] for r in parts)
    passed = seconds >= REQUIRED_SECONDS and all(
        r["mfu"] >= 0.3
        and 0 <= r["wait_s"] < 0.05 * r["seconds"]
        and 0 < r["peak_gib"] <= step_schedule.HIGH
        for r in parts
    )
    return dict(
        seconds=seconds,
        flops=work,
        wait_s=wait,
        mfu=work / (demand.PEAK * seconds),
        wait_fraction=wait / seconds,
        passed=passed,
    )


def _windows(case, models):
    windows = {}
    for key, trainer in models.items():
        _, peak, clip = stability.STAGES[case.stage]
        trainer.optimizer = step_training.FusedAdamW(trainer.net, steps=10000, peak=peak)
        trainer.optimizer.zero_grad(set_to_none=True)
        trainer.watch = stability.Watch()
        trainer.clip = clip
        trainer.stage = case.stage
        windows[key] = learner.Window(trainer, initial=0, target=case.target)
    return windows


def measure(case, fd, pipe, device, models):
    slots = Slots(case.batch, case.rows, 512, fd=fd)
    windows = _windows(case, models)
    remaining = heads(case)
    plan = case.plan
    if plan.batch != case.batch or any(v % case.batch for v in remaining.values()):
        raise ValueError("unqualified batch size")
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    def update(batch, i):
        key = batch.classification
        remaining[key] -= len(batch.values)
        if remaining[key] < 0:
            raise ValueError("unexpected specialist")
        start = time.monotonic()
        with step_training.interval(device) as span:
            result = windows[key].add(batch, last=not remaining[key], **plan.options())
        stats = a100.memory()
        norm = result["grad_norm"]
        gradient = f"{norm:.4f}" if norm is not None else "accumulating"
        print(
            f"stage=training trial={case.stage} step={i}/{case.count // case.batch} "
            f"seconds={time.monotonic() - start:.3f} loss={result['loss']:.5f} "
            f"grad_norm={gradient} window={result['window']} cuda_span_s={span['cuda_span_s']:.5f} "
            f"allocated_gib={stats['allocated_gib']:.2f} reserved_gib={stats['reserved_gib']:.2f} "
            f"peak_gib={stats['peak_gib']:.2f}",
            flush=True,
        )
        return dict(**result, **stats, **span)

    try:
        with step_training.flash():
            pinned.consume(case.count // case.batch, pipe, slots, device, update)
        if any(remaining.values()) or any(w.pending for w in windows.values()):
            raise ValueError("incomplete qualification")
    finally:
        slots.close()


def accelerator(pipe, fds, phase):
    start = time.monotonic()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    graph.install(Path("/packet/upstream"))
    notes = []
    device = a100.setup(notes.append, optimizer="adamw-fused")
    models = {}
    warm = replace(step_schedule.select(313, 36), batch=4)
    for cls in (True, False):
        trainer = stability.make("A", cls, steps=10000, device=device)
        models[cls] = trainer
        step_training.proof(
            trainer, step_sweep._resident(warm, cls, device), warm.options(), notes.append
        )
    if phase == "gate":
        from . import step_gate

        step_gate.resident(models, device, notes, start)
        torch.cuda.empty_cache()
    pipe.send(("ready", notes))
    for case, fd in zip(cases(phase), fds, strict=True):
        measure(case, fd, pipe, device, models)


def _stage(case, parent, fd, emit, deadline):
    stage = case.stage
    plan = case.plan
    emit(
        dict(
            section="case",
            recorded_spans=True,
            graph_version=graph.VERSION,
            equal_version=equal.VERSION,
            schedule=reuse.VERSION if case.repeat else "tall",
            target=case.target,
            plan=asdict(plan),
            **asdict(case),
        )
    )
    receipts = []

    def record(event):
        if event["section"] == "update":
            receipts.append(event)
        emit(dict(section=f"feeder-{stage}", event=event))

    print(
        f"stage=training start trial={stage} rows={case.rows} width=512 "
        f"batch={case.batch} workers={case.workers}",
        flush=True,
    )
    result = live_training.supply(
        case,
        parent,
        fd,
        record,
        deadline,
        batch_size=case.batch,
        memory=min(3600, (25 if isinstance(case, Measured) else 36) * 1024 // case.workers),
        pinned=True,
    )
    if not all(r["pinned"] for r in receipts):
        raise ValueError("failed pinned copy")
    result.update(
        peak_gib=max(r["peak_gib"] for r in receipts),
        full_copy_s=sum(r["full_copy_s"] for r in receipts),
        updates=sum(r["stepped"] for r in receipts),
    )
    emit(dict(section="live", status="complete", stage=stage, **result))
    print(
        f"stage=verification trial={stage} seconds={result['seconds']:.3f} "
        f"mfu={result['mfu']:.5f} wait={result['wait_fraction']:.5f}",
        flush=True,
    )
    return result


def run(phase, emit):
    if phase not in ("feeder", "gate") or torch.cuda.is_initialized():
        raise RuntimeError("expected CPU-only feeder supervisor")
    began = time.monotonic()
    deadline = began + gpu_budget.resources(phase)["timeout"] - 65
    with ExitStack() as stack:
        fds = []
        trials = cases(phase)
        for c in trials:
            f = stack.enter_context(tempfile.TemporaryFile())
            f.truncate(Slots.size(c.batch, c.rows, 512))
            fds.append(f.fileno())
        parent, child = Pipe()
        stack.enter_context(parent)
        stack.enter_context(child)
        handles = (child.fileno(), *fds)
        cmd = [sys.executable, "-BPu", "-m", "graph_supply.step_feeder", phase, *map(str, handles)]
        process = stack.enter_context(subprocess.Popen(cmd, pass_fds=handles))
        child.close()
        try:
            for note in live_training._receive(parent, "ready", deadline):
                emit(note)
            parts = [
                _stage(c, parent, fd, emit, deadline) for c, fd in zip(trials, fds, strict=True)
            ]
            if process.wait(timeout=15):
                raise RuntimeError("learner exited abnormally")
            stats = gate(parts)
            emit(
                dict(section="feeder", status="complete", wall_s=time.monotonic() - began, **stats)
            )
            print(
                f"stage=feeder seconds={stats['seconds']:.3f} mfu={stats['mfu']:.5f} "
                f"wait={stats['wait_fraction']:.5f} passed={stats['passed']}",
                flush=True,
            )
        except Exception as exc:
            emit(
                dict(section="feeder", status="failed", reason=f"{type(exc).__name__} {exc}"[:300])
            )
            raise
        finally:
            if process.poll() is None:
                process.kill()


if __name__ == "__main__":
    from multiprocessing.connection import Connection

    with Connection(int(sys.argv[2])) as pipe:
        accelerator(pipe, [int(fd) for fd in sys.argv[3:]], sys.argv[1])
