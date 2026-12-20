"""Single-device capacity experiment. No checkpoint is loaded, retained or exported."""

import gc
import json
import statistics
import sys
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import torch

from . import learner, plan, worker
from .transport import Batch


@dataclass(frozen=True)
class Case:
    name: str
    column_tile: int | None
    row_tokens: int
    rows: int = 4096
    classification: bool = True
    width: int = 512
    warmup: int = 2
    steps: int = 6
    tiled: bool = False
    packed: bool = False
    pooled: bool = False
    batch_size: int = 1
    bf16_grid: bool = False


def resident_cases():
    # Keep one full table per update. Never substitute a narrower shape on OOM.
    return (
        Case("original", 8, 16384),
        Case("large-tiles", 64, 262144),
        Case("larger-tiles", 128, 524288),
        Case("no-recompute", None, 262144),
        Case("regression", 64, 262144, classification=False),
        Case("tall", 32, 262144, rows=10240, steps=4),
    )


def stage_cases():
    # One classifier and one regressor per curriculum height. At larger sizes
    # retain the common grid, then rematerialize only the current tile.
    return tuple(
        Case(
            f"{n}-{head}",
            tile,
            1024 * 516,
            rows=n,
            classification=head == "classification",
            steps=4,
            tiled=True,
        )
        for n, tile in zip(learner.demand.STAGES, (None, 32, 8), strict=True)
        for head in ("classification", "regression")
    )


def operator_cases():
    """Evaluate schedule changes on identical examples with a common optimizer."""
    return tuple(
        Case(
            f"{rows}-{name}",
            {4096: None, 25000: 32, 60000: 8}[rows],
            1024 * 516,
            rows=rows,
            steps=5 if rows == 4096 else 4,
            tiled=True,
            packed=packed,
            pooled=pooled,
        )
        for rows, name, packed, pooled in (
            (4096, "dense", False, False),
            (4096, "packed", True, False),
            (4096, "pool", False, True),
            (4096, "packed-pool", True, True),
            (25000, "dense", False, False),
            (25000, "pool", False, True),
            (25000, "packed-pool", True, True),
            (60000, "packed-pool", True, True),
        )
    )


def storage_cases():
    return tuple(
        replace(
            base,
            name=f"{base.name}-{dtype}",
            warmup=2 if base.rows == 4096 else 1,
            steps=6 if base.rows == 4096 else 3,
            packed=True,
            pooled=True,
            bf16_grid=dtype == "bf16",
        )
        for base in stage_cases()
        for dtype in ("normal", "bf16")
    )


def cases_for(phase):
    return {
        "stages": stage_cases,
        "resident": resident_cases,
        "operators": operator_cases,
        "storage": storage_cases,
    }[phase]()


def settings(case):
    from r0.modules.model import TableSchedule

    if case.tiled:
        return dict(
            schedule=TableSchedule(
                columns=case.column_tile or case.width,
                rows=case.row_tokens // (case.width + 4),
                recompute=case.column_tile is not None,
                packed=case.packed,
                pooled=case.pooled,
                bf16_grid=case.bf16_grid,
            )
        )
    return dict(row_tokens=case.row_tokens, column_tile=case.column_tile)


def request(case):
    # Fixed addresses known to have passed admission at full width. Draw each again.
    return {
        (4096, True): plan.Job(5, "typed", 2, 4096, 1000100005),
        (4096, False): plan.Job(32, "native", 0, 4096, 1000100031),
        (10240, True): plan.Job(12, "typed", 2, 10240, 1000120012),
        (25000, True): plan.Job(29, "typed", 2, 25000, 1000130029),
        (25000, False): plan.Job(7, "native", 0, 25000, 1000130007),
        (60000, True): plan.Job(16, "typed", 2, 60000, 1000140016),
        (60000, False): plan.Job(0, "native", 0, 60000, 1000140000),
    }[case.rows, case.classification]


def resident_input(case, device, emit):
    return prepare(request(case), device, emit)


def prepare(job, device, emit, *, required=True):
    example, stats = plan.produce(job)
    emit(dict(section="proposal", **stats))
    if example is None:
        if not required and stats["status"] == "refused" and stats["reason"]:
            return None
        raise RuntimeError(f"resident input refused {stats['reason']}")
    if example.values.shape != (job.rows, 512):
        raise ValueError("unexpected resident table shape")
    stats.update(location=example.location, scale=example.scale)
    batch = Batch(example.values[None], example.support[None], example.labels[None], (stats,))
    return learner.tensors(batch, device=device)


def verify_device(count, model, memory, bf16):
    if count != 1 or "A100" not in model or memory < 75 * 2**30 or not bf16:
        raise RuntimeError("expected one A100 80 GB with BF16")


def setup(emit, *, optimizer="muon-v2-fp32"):
    count = torch.cuda.device_count()
    if not count:
        raise RuntimeError("expected one A100 80 GB with BF16")
    device = torch.device("cuda", 0)
    props = torch.cuda.get_device_properties(device)
    verify_device(count, props.name, props.total_memory, torch.cuda.is_bf16_supported())
    emit(
        dict(
            section="device",
            gpu=props.name,
            count=count,
            bytes=props.total_memory,
            capability=list(torch.cuda.get_device_capability(device)),
            peak=learner.demand.PEAK,
            precision="bf16",
            optimizer=optimizer,
            layout="v2",
            profile="paper",
        )
    )
    print(f"stage=setup gpu={props.name} torch={torch.__version__}", flush=True)
    return device


def memory():
    return dict(
        allocated_gib=torch.cuda.memory_allocated() / 2**30,
        peak_gib=torch.cuda.max_memory_allocated() / 2**30,
        reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
    )


def profile_update(trainer, batch, options, *, step=1):
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as trace:
        trainer.update(batch, step=step, **options)
        torch.cuda.synchronize()
    stats = trace.key_averages()

    def top(metric):
        return [
            dict(operator=op.key, calls=op.count, ms=getattr(op, metric) / 1000)
            for op in sorted(stats, key=lambda r: -getattr(r, metric))[:32]
            if getattr(op, metric) > 0
        ]

    return dict(
        device=top("self_device_time_total"),
        host=top("self_cpu_time_total"),
        backends={r.key: r.count for r in stats if "scaled_dot_product" in r.key},
    )


def warm(trainer, batch, options, step):
    # Observe a real attention projection rather than inferring dtype from the config.
    seen = []

    def record(module, args, result):
        seen.append(str(result.dtype))

    handle = trainer.net.icl[0].q.register_forward_hook(record)
    try:
        row = trainer.update(batch, step=step, **options)
    finally:
        handle.remove()
    if not seen or any(t != "torch.bfloat16" for t in seen):
        raise RuntimeError("attention did not use BF16")
    return dict(dtype=seen[0], **row)


def trial(case, batch, device, emit, *, profile=False):
    trainer = learner.Training(case.classification, device=device)
    options = settings(case)
    params = sum(p.numel() for p in trainer.net.parameters())
    if profile:
        return profile_update(trainer, batch, options)
    batches = batch if isinstance(batch, tuple) else (batch,)
    if not batches or any(len(b.values) != case.batch_size for b in batches):
        raise ValueError("unexpected physical batch size")
    if case.bf16_grid:
        from . import precision

        print(f"stage=precision case={case.name} gradient comparison", flush=True)
        details = precision.compare(trainer, batches[0], options["schedule"])
        emit(dict(section="precision", name=case.name, **details))
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    for step in range(1, case.warmup + 1):
        start = time.monotonic()
        row = warm(trainer, batches[(step - 1) % len(batches)], options, step)
        torch.cuda.synchronize()
        seconds = time.monotonic() - start
        emit(dict(section="warmup", name=case.name, step=step, seconds=seconds, **memory(), **row))
        print(
            f"stage=warmup case={case.name} step={step} seconds={seconds:.3f} "
            f"loss={row['loss']:.5f} peak_gib={memory()['peak_gib']:.2f}",
            flush=True,
        )
    torch.cuda.reset_peak_memory_stats()
    measured = []
    start = time.monotonic()
    for i in range(case.steps):
        tick = time.monotonic()
        step = i + case.warmup + 1
        row = trainer.update(batches[i % len(batches)], step=step, **options)
        torch.cuda.synchronize()
        row.update(step=step, seconds=time.monotonic() - tick)
        measured.append(row)
        print(
            f"stage=training case={case.name} step={step} loss={row['loss']:.5f} "
            f"grad_norm={row['grad_norm']:.3f} peak_gib={memory()['peak_gib']:.2f} "
            f"seconds={row['seconds']:.3f}",
            flush=True,
        )
    elapsed = time.monotonic() - start
    result = learner.rates(
        measured, rows=case.rows, features=case.width, elapsed=elapsed, wait=0.0, pooled=case.pooled
    )
    # No supply verdict can be inferred while using resident inputs.
    del result["wait_passed"]
    return dict(
        parameters=params,
        updates=measured,
        median_s=statistics.median(r["seconds"] for r in measured),
        **memory(),
        **result,
    )


def resident(device, emit, *, phase="resident"):
    inputs = {}
    cases = cases_for(phase)
    for case in cases:
        key = case.rows, case.classification
        if key not in inputs:
            inputs[key] = resident_input(case, device, emit)
    trials = (*cases, cases[1]) if phase == "resident" else cases
    for i, case in enumerate(trials):
        profiling = i == len(cases)
        section = "profile" if profiling else "resident"
        print(f"stage={section} case={case.name} rows={case.rows} width={case.width}", flush=True)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        info = dict(section=section, address=request(case).address, **asdict(case))
        info["classification_head"] = info.pop("classification")
        batch = inputs[case.rows, case.classification]
        try:
            result = trial(case, batch, device, emit, profile=profiling)
        except torch.cuda.OutOfMemoryError as exc:
            emit(dict(status="oom", reason=str(exc)[:800], **info, **memory()))
            print(f"stage={section} case={case.name} status=oom", flush=True)
            continue
        emit(dict(status="complete", **info, **result))
        if not profiling:
            print(
                f"stage={section} case={case.name} mfu={result['mfu']:.5f} "
                f"tables_per_second={result['tables_per_second']:.3f} "
                f"peak_gib={result['peak_gib']:.2f}",
                flush=True,
            )


def main(phase, out):
    from threadpoolctl import threadpool_limits

    from .gpu_budget import CHAINS, LONG, STREAM

    torch.set_num_threads(1)
    worker.prepare(Path("/packet/upstream.tar.gz"))
    torch.set_num_interop_threads(1)
    with threadpool_limits(limits=1), out.open("x") as f:

        def emit(row):
            print(json.dumps(row, allow_nan=False, separators=(",", ":")), file=f, flush=True)

        emit(dict(section="host", phase=phase, **worker.host()))
        if phase in ("resident", "stages", "operators", "storage"):
            device = setup(emit)
            resident(device, emit, phase=phase)
            if phase == "operators":
                from . import attention

                attention.profile(device, emit)
        elif phase == "queries":
            from . import queries

            queries.run(setup(emit, optimizer="adamw-fused"), emit)
        elif phase == "candidate":
            from . import candidate

            candidate.run(emit)
        elif phase == "regional":
            from . import regional

            regional.run(emit)
        elif phase == "law":
            from . import law_sweep

            law_sweep.run(phase, setup(emit, optimizer="adamw-fused"), emit)
        elif phase in ("feeder", "gate"):
            from . import step_feeder

            step_feeder.run(phase, emit)
        elif phase == "sweep":
            from . import step_sweep

            step_sweep.run(phase, setup(emit, optimizer="adamw-fused"), emit)
        elif phase in ("sizes", "lengths", "coverage"):
            from . import sizes

            sizes.run(phase, setup(emit), emit)
        elif phase in (
            "variable16",
            "variable24",
            "variable32",
            "shared24",
            "packed24",
            *CHAINS,
            *STREAM,
            *LONG,
        ):
            from . import variable_gpu

            variable_gpu.run(phase, emit)
        elif phase in ("batch4", "batch25", "batch60"):
            from . import batching

            batching.run(phase, setup(emit), emit)
        elif phase in (
            "live",
            "live25",
            "live60",
            "mixed4",
            "mixed25",
            "mixed60",
            "flex4",
            "reuse4",
            "tail4",
            "exact4",
            "rates4",
            "ramp4",
        ):
            from . import live_training

            live_training.run(phase, emit)
        else:
            raise ValueError("unrecognized measurement")


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
