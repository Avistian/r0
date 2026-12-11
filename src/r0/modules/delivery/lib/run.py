"""Measure complete optimizer updates including source startup and teardown."""

import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import torch

from r0.modules.delivery.lib.contracts import Manifest
from r0.modules.delivery.lib.events import Events
from r0.modules.delivery.lib.report import summarize_case, write_json
from r0.modules.delivery.lib.source import DeliverySource
from r0.modules.training import ExecutionBudget, Trainer, TrainingConfig, memory_bytes


def run_delivery_case(
    manifest: Manifest,
    config: TrainingConfig,
    out: Path,
    *,
    passes: int = 4,
    mode: str = "stream",
    compression: str = "stored",
    workers: int = 1,
    prefetch: int = 1,
    cache_bytes: int = 2**30,
    storage_bytes: int = 5 * 2**30,
    batch_datasets: int = 1,
) -> dict[str, Any]:
    if (out / "case.json").exists():
        raise ValueError("case exists; choose a fresh output directory")
    if (
        type(batch_datasets) is not int
        or batch_datasets < 1
        or len(manifest.tasks) % batch_datasets
    ):
        raise ValueError("manifest must contain complete positive dataset batches")
    updates_per_pass = len(manifest.tasks) // batch_datasets
    start = time.monotonic()
    events = Events(out / "events.jsonl")
    config = replace(config, max_steps=updates_per_pass * passes)
    write_json(
        out / "case.json",
        {
            "manifest": manifest.document(),
            "config": asdict(config),
            "mode": mode,
            "compression": compression,
            "passes": passes,
            "workers": workers,
            "prefetch": prefetch,
            "cache_bytes": cache_bytes,
            "storage_bytes": storage_bytes,
            "batch_datasets": batch_datasets,
        },
    )
    events.emit(
        "case_started",
        manifest=manifest.identity,
        mode=mode,
        compression=compression,
        workers=workers,
        prefetch=prefetch,
    )
    budget = ExecutionBudget(
        out / "budget.json",
        max_steps=config.max_steps,
        max_seconds=config.max_wall_seconds,
        memory_gib=config.max_memory_gib,
    )
    cuda = config.device == "cuda"
    begin = end = None
    if cuda:
        torch.cuda.set_per_process_memory_fraction(0.75)  # pyright: ignore[reportUnknownMemberType] -- torch stub
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    source: DeliverySource | None = None
    trainer: Trainer | None = None
    status = "FAILED"
    budget.start()
    try:
        source = DeliverySource(
            manifest,
            out,
            passes=passes,
            mode=mode,
            compression=compression,
            workers=workers,
            prefetch=prefetch,
            cache_bytes=cache_bytes,
            storage_bytes=storage_bytes,
            batch_datasets=batch_datasets,
            ready=begin.record if begin is not None else None,
        )
        source.prepare()
        trainer = Trainer(config, out / "training", source=source, budget=budget)
        events.emit("startup_complete", seconds=time.monotonic() - start)
        for _ in range(config.max_steps):
            budget.check()
            record = trainer.step()
            device_seconds = None
            if begin is not None and end is not None:
                end.record()
                end.synchronize()
                device_seconds = begin.elapsed_time(end) / 1000
            events.emit(
                "update",
                step=record.step,
                task_ids=record.task_ids,
                targets=record.examples,
                seconds=record.seconds,
                device_seconds=device_seconds,
                host_bytes=memory_bytes(),
                gpu_bytes=torch.cuda.max_memory_reserved() if cuda else 0,
                loss=record.overall_loss,
            )
            if record.step % updates_per_pass == 0:
                pass_number = record.step // updates_per_pass
                if pass_number in (1, 2, 4):
                    events.emit(
                        "pass_complete",
                        pass_number=pass_number,
                        seconds=time.monotonic() - start,
                        targets=record.examples,
                        exposures=record.tasks,
                    )
        trainer.checkpoint()
        status = "COMPLETED"
    except Exception as error:
        events.emit("case_failure", error=str(error), error_type=type(error).__name__)
    finally:
        if trainer is not None:
            trainer.finish(status)
        elif source is not None:
            source.close()
        budget.pause()
        events.emit(
            "case_finished",
            status=status,
            seconds=time.monotonic() - start,
            host_bytes=memory_bytes(),
        )
    report = summarize_case(out)
    write_json(out / "report.json", report)
    return report
