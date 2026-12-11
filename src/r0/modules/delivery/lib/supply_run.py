"""Warm up, then measure sustained complete optimizer updates."""

import math
import os
import time
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from r0.modules.delivery.lib.contracts import Manifest
from r0.modules.delivery.lib.report import read_events, write_json
from r0.modules.delivery.lib.supply_profile import summarize_profiles
from r0.modules.delivery.lib.supply_source import SupplySource
from r0.modules.delivery.lib.supply_trace import capture_trace
from r0.modules.training import ExecutionBudget, Trainer, TrainingConfig


def summarize_supply_case(out: Path) -> dict[str, Any]:
    events = read_events(out / "supply-events.jsonl")
    updates = [e for e in events if e["event"] == "supply_update"]
    measured = [e for e in updates if e["phase"] == "measure"]
    given = [e for e in events if e["event"] == "delivered"]
    generated = [e for e in events if e["event"] == "generated"]
    acknowledged = [e["index"] for e in events if e["event"] == "acknowledged"]
    starts = [e for e in events if e["event"] == "measurement_started"]
    ends = [e for e in events if e["event"] == "measurement_finished"]
    config = next(e for e in events if e["event"] == "supply_started")
    finished = [e for e in events if e["event"] == "supply_finished"]
    seconds = ends[-1]["finished"] - starts[0]["started"] if starts and ends else None
    targets = sum(e["targets"] for e in measured)
    produced_targets = sum(
        g["targets"]
        for g in generated
        if starts
        and ends
        and starts[0]["started"] <= g.get("received", g["finished"]) <= ends[-1]["finished"]
    )
    batch_size = config["batch_size"]
    reconciled = (
        len(given) == len(updates) * batch_size
        and all(
            u["step"] == i + 1
            and u["datasets"] == batch_size
            and u["task_ids"]
            == [g["episode_id"] for g in given[i * batch_size : (i + 1) * batch_size]]
            and u["targets"]
            == sum(g["targets"] for g in given[i * batch_size : (i + 1) * batch_size])
            for i, u in enumerate(updates)
        )
        and [g["index"] for g in given] == list(range(len(given)))
    )
    generated_by_index = {e["index"]: e for e in generated}
    identities_match = len(generated_by_index) == len(generated) and all(
        generated_by_index.get(
            g["index"] if config["mode"] == "stream" else g["index"] % config["resident_pool_size"],
            {},
        ).get("key")
        == g["key"]
        for g in given
    )
    reconciled = reconciled and identities_match and acknowledged == list(range(len(given)))
    fresh = config["mode"] == "stream" and len({g["key"] for g in given}) == len(given)
    # Union of actual generation wall spans intersected with training spans.
    # This is temporal CPU/GPU-pipeline overlap, not a GPU occupancy measurement.
    intervals: list[list[float]] = []
    for g in sorted(generated, key=lambda e: e["started"]):
        if intervals and g["started"] <= intervals[-1][1]:
            intervals[-1][1] = max(intervals[-1][1], g["finished"])
        else:
            intervals.append([g["started"], g["finished"]])
    overlap = sum(
        max(0.0, min(u["finished"], b) - max(u["ready"], a)) for u in measured for a, b in intervals
    )
    complete = bool(finished and finished[-1]["status"] == "COMPLETED" and reconciled and ends)
    return {
        **summarize_profiles(events, measured, seconds),
        "status": "COMPLETED" if complete else "INCOMPLETE",
        "mode": config["mode"],
        "workers": config["workers"],
        "prefetch": config["prefetch"],
        "warmup_updates": len(updates) - len(measured),
        "warmup_seconds": next(
            (e["seconds"] for e in events if e["event"] == "warmup_finished"), 0.0
        ),
        "measured_updates": len(measured),
        "measured_targets": targets,
        "produced_targets_during_measurement": produced_targets,
        "production_to_consumption_ratio": produced_targets / targets if targets else None,
        "measured_datasets": len(measured) * batch_size,
        "batch_size": batch_size,
        "measured_seconds": seconds,
        "targets_per_second": targets / seconds if seconds else None,
        "data_wait_seconds": sum(e["wait"] for e in measured),
        "data_wait_fraction": sum(e["wait"] for e in measured) / seconds if seconds else None,
        "generation_training_overlap_seconds": overlap,
        "learner_device_span_seconds": sum(e["device_seconds"] for e in measured)
        if measured and all(e.get("device_seconds") is not None for e in measured)
        else None,
        "fresh_tasks": fresh,
        "distinct_consumed_tasks": len({g["key"] for g in given}),
        "accounting_reconciled": reconciled,
        "peak_inflight": finished[-1]["peak_inflight"] if finished else None,
        "peak_gpu_bytes": finished[-1]["peak_gpu_bytes"] if finished else None,
        "instrumented": config.get("instrumented", False),
        "backend": config.get("backend", "threads"),
        "worker_backend": config.get("backend", "threads") + "; one numerical-library thread",
    }


def run_supply_case(
    manifest: Manifest,
    config: TrainingConfig,
    out: Path,
    *,
    mode: str = "stream",
    batch_size: int = 1,
    backend: str = "threads",
    profile: bool = False,
    workers: int = 1,
    prefetch: int = 4,
    warmup_seconds: float = 10,
    measure_seconds: float = 60,
    min_updates: int = 256,
) -> dict[str, Any]:
    if any(not math.isfinite(v) or v <= 0 for v in (warmup_seconds, measure_seconds)):
        raise ValueError("measurement durations must be positive and finite")
    if type(min_updates) is not int or min_updates < 1:
        raise ValueError("minimum updates must be a positive integer")
    if (out / "supply-events.jsonl").exists():
        raise ValueError("use a fresh supply output directory")
    write_json(
        out / "supply-config.json", {"manifest": manifest.document(), "training": asdict(config)}
    )
    cuda = config.device == "cuda"
    begin = end = None
    if cuda:
        torch.cuda.set_per_process_memory_fraction(0.75)  # pyright: ignore[reportUnknownMemberType] -- torch stub
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    source = SupplySource(
        manifest,
        out,
        mode=mode,
        workers=workers,
        prefetch=prefetch,
        batch_size=batch_size,
        backend=backend,
        ready=begin.record if begin is not None else None,
    )
    events = source.events
    events.emit(
        "supply_started",
        mode=mode,
        trainer_pid=os.getpid(),
        workers=workers,
        prefetch=prefetch,
        warmup_seconds=warmup_seconds,
        measure_seconds=measure_seconds,
        min_updates=min_updates,
        template_count=len(manifest.tasks),
        instrumented=profile,
        batch_size=batch_size,
        backend=backend,
        resident_pool_size=source.pool_size,
    )
    budget = ExecutionBudget(
        out / "budget.json",
        max_steps=config.max_steps,
        max_seconds=config.max_wall_seconds,
        memory_gib=config.max_memory_gib,
    )
    trainer = None
    status = "INCOMPLETE"
    budget.start()
    try:
        source.prepare()
        trainer = Trainer(config, out / "training", source=source, budget=budget)
        for phase, duration, minimum in (
            ("warmup", warmup_seconds, math.ceil(len(manifest.tasks) / batch_size)),
            ("measure", measure_seconds, min_updates),
        ):
            if cuda:
                torch.cuda.synchronize()
            start = time.monotonic()
            count = 0
            if phase == "measure":
                events.emit("measurement_started", started=start)
            with capture_trace(out, cuda=cuda) if profile and phase == "measure" else nullcontext():
                while (
                    count < minimum
                    or time.monotonic() - start < duration
                    or (count * batch_size) % len(manifest.tasks)
                ):
                    budget.check()
                    record = trainer.step()
                    device_seconds = None
                    if begin is not None and end is not None:
                        end.record()
                        end.synchronize()
                        device_seconds = begin.elapsed_time(end) / 1000
                    finished = time.monotonic()
                    events.emit(
                        "supply_update",
                        phase=phase,
                        step=record.step,
                        task_ids=record.task_ids,
                        targets=source.last_targets,
                        datasets=batch_size,
                        device_seconds=device_seconds,
                        wait=source.last_wait,
                        stages=source.last_stages,
                        ready=source.ready_at,
                        finished=finished,
                    )
                    count += 1
            if phase == "measure":
                events.emit("measurement_finished", finished=time.monotonic())
            else:
                events.emit("warmup_finished", seconds=time.monotonic() - start)
        status = "COMPLETED"
    except Exception as error:
        events.emit("case_failure", error=str(error), error_type=type(error).__name__)
        raise
    finally:
        try:
            if trainer is not None:
                trainer.finish(status)
            else:
                source.close()
        finally:
            try:
                source.close()
            finally:
                budget.pause()
                events.emit(
                    "supply_finished",
                    status="INCOMPLETE" if source.producer_errors else status,
                    peak_inflight=source.peak_inflight,
                    peak_gpu_bytes=torch.cuda.max_memory_reserved() if cuda else 0,
                )
                report = summarize_supply_case(out)
                write_json(out / "report.json", report)
    return report
