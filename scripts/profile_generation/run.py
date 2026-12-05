"""Paired CPU/CUDA stage timings and profiles; explicit unsupported/failure records."""

import argparse
import cProfile
import gc
import hashlib
import json
import platform
import pstats
import signal
import time
from dataclasses import asdict, replace
from pathlib import Path

import torch
from cases import cases, parallel_request

from r0.modules import generation as g
from r0.modules.generation.lib.requests import generate_requested, record_matches


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


def timed(device, call):
    sync(device)
    start = time.perf_counter()
    result = call()
    sync(device)
    return result, time.perf_counter() - start


def tensor_hash(task):
    return hashlib.sha256(
        task.inputs.cpu().numpy().tobytes() + task.targets.cpu().numpy().tobytes()
    ).hexdigest()


def compare(a, b):
    maxima = {}
    for name in (
        "inputs",
        "targets",
        "scores",
        "probabilities",
        "context_indices",
        "query_indices",
    ):
        x, y = getattr(a, name), getattr(b, name)
        if x is None or y is None:
            assert x is y, name
            continue
        x, y = x.cpu(), y.cpu()
        assert x.dtype == y.dtype, name
        assert x.shape == y.shape, name
        if x.is_floating_point():
            torch.testing.assert_close(x, y, rtol=1e-10, atol=1e-10, equal_nan=True)
            maxima[name] = float((x - y).abs().nan_to_num().max())
        else:
            assert torch.equal(x, y), name
    assert a.classes == b.classes
    assert a.feature_schema == b.feature_schema
    return maxima


def profile(request, out):
    profiler = cProfile.Profile()
    profiler.enable()
    try:
        task = generate_requested(request, request.start)
    finally:
        profiler.disable()
        profiler.dump_stats(str(out))
    stats = pstats.Stats(profiler)
    rows = [
        dict(
            file=k[0],
            line=k[1],
            function=k[2],
            primitive_calls=v[0],
            calls=v[1],
            self_seconds=v[2],
            cumulative_seconds=v[3],
        )
        for k, v in stats.stats.items()
    ]
    return dict(
        table_hash=tensor_hash(task),
        total_seconds=stats.total_tt,
        self_top=sorted(rows, key=lambda x: -x["self_seconds"])[:30],
        cumulative_top=sorted(rows, key=lambda x: -x["cumulative_seconds"])[:30],
    )


def timeout(_signum, _frame):
    raise TimeoutError("diagnostic case wall cap reached; no retry")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--start-case", type=int, default=0)
    parser.add_argument("--stop-case", type=int, default=155)
    parser.add_argument("--skip-parallel", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.start_case < args.stop_case <= 155:
        parser.error("case interval must be within [0, 155)")
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    signal.signal(signal.SIGALRM, timeout)
    gpu = torch.cuda.is_available()
    environment = dict(
        torch=torch.__version__,
        platform=platform.platform(),
        cuda_build=torch.version.cuda,
        cuda_available=gpu,
        gpu_name=torch.cuda.get_device_name(0) if gpu else None,
        threads=torch.get_num_threads(),
        scope="diagnostic; not sustained throughput",
        case_interval=[args.start_case, args.stop_case],
        skip_parallel=args.skip_parallel,
    )
    (args.out / "environment.json").write_text(json.dumps(environment, indent=2))
    if gpu:
        torch.zeros(1, device="cuda")
        sync("cuda")
    started = time.monotonic()

    def emit(row):
        with (args.out / "events.jsonl").open("a") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
        print(json.dumps({k: v for k, v in row.items() if k != "profile"}), flush=True)

    workload = list(cases(args.smoke))
    (args.out / "schedule.json").write_text(
        json.dumps(
            [dict(name=name, request=asdict(req), profile=prof) for name, req, prof in workload]
        )
    )
    for index, (name, request, do_profile) in enumerate(workload):
        if not args.start_case <= index < args.stop_case:
            continue
        cpu = None
        for device in ("cpu", "cuda"):
            row = dict(case=index, name=name, device=device, stage="admission")
            if time.monotonic() - started > 640:
                emit({**row, "status": "NOT_RUN_TOTAL_CAP"})
                continue
            if device == "cuda" and not gpu:
                emit({**row, "status": "NOT_RUN_NO_CUDA"})
                continue
            signal.alarm(30)
            try:
                req, row["admission_seconds"] = timed(
                    device, lambda request=request, device=device: replace(request, device=device)
                )
                if device == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                row["stage"] = "generation"
                task, row["generation_seconds"] = timed(
                    device, lambda req=req: generate_requested(req, req.start)
                )
                row["output_device"] = str(task.inputs.device)
                row["stage"] = "request-validation"
                valid, row["validation_seconds"] = timed(
                    device,
                    lambda task=task, req=req: record_matches(
                        json.loads(task.recipe_json), req, req.start
                    ),
                )
                assert valid
                path = args.out / f"{index}-{device}.zip"
                row["stage"] = "save"
                _, row["save_seconds"] = timed(
                    device,
                    lambda path=path, req=req, task=task: g.save_group(
                        path, [(req.start, task)], max_bytes=8 * 1024**2
                    ),
                )
                row["archive_bytes"] = path.stat().st_size
                row["stage"] = "reload"
                loaded, row["reload_seconds"] = timed(
                    device, lambda path=path: next(g.load_group(path))
                )
                compare(task, loaded)
                row["table_hash"] = tensor_hash(task)
                row["stage"] = "agreement"
                if device == "cpu":
                    cpu = task
                elif cpu is not None:
                    row["cpu_cuda_error"] = compare(cpu, task)
                    row["cuda_peak_allocated"] = torch.cuda.max_memory_allocated()
                row["status"] = "PASS"
            except Exception as error:
                row.update(status="ERROR", error_type=type(error).__name__, error=str(error))
            finally:
                signal.alarm(0)
            emit(row)
        if do_profile and cpu is not None and time.monotonic() - started < 640:
            signal.alarm(30)
            try:
                result = profile(request, args.out / f"{index}.prof")
                assert result["table_hash"] == tensor_hash(cpu)
                emit(
                    dict(case=index, name=name, device="cpu-profile", status="PASS", profile=result)
                )
            except Exception as error:
                emit(
                    dict(
                        case=index,
                        name=name,
                        device="cpu-profile",
                        status="ERROR",
                        error=str(error),
                    )
                )
            finally:
                signal.alarm(0)
        cpu = task = loaded = None
        gc.collect()
        if gpu:
            torch.cuda.empty_cache()
    if gpu and not args.smoke and not args.skip_parallel and time.monotonic() - started < 690:
        for family in ("analytic/linear", "network/dense"):
            row = dict(name=family, device="cuda", stage="kernel-profile")
            signal.alarm(30)
            try:
                request = parallel_request(family, "cuda", rows=1024)
                with torch.profiler.profile(
                    activities=[
                        torch.profiler.ProfilerActivity.CPU,
                        torch.profiler.ProfilerActivity.CUDA,
                    ]
                ) as profiler:
                    task = generate_requested(request, request.start)
                    sync("cuda")
                row["operators"] = [
                    dict(
                        name=e.key,
                        calls=e.count,
                        self_cpu_us=e.self_cpu_time_total,
                        self_device_us=e.self_device_time_total,
                    )
                    for e in profiler.key_averages()
                ]
                row["status"] = "PASS"
            except Exception as error:
                row.update(status="ERROR", error=str(error))
            finally:
                signal.alarm(0)
            emit(row)
    if args.skip_parallel:
        (args.out / "completion.json").write_text(
            json.dumps({"seconds": time.monotonic() - started})
        )
        return
    for family in ("analytic/linear", "network/dense", "graph/lin"):
        for device in ("cpu", "cuda") if gpu else ("cpu",):
            reference = None
            for workers in (1, 2, 4):
                row = dict(name=family, device=device, workers=workers, stage="parallel")
                if args.smoke or time.monotonic() - started > 760:
                    emit({**row, "status": "NOT_RUN_SMOKE" if args.smoke else "NOT_RUN_TOTAL_CAP"})
                    continue
                signal.alarm(50)
                try:
                    req = parallel_request(family, device)
                    folder = args.out / f"parallel-{family.replace('/', '-')}-{device}-{workers}"
                    result, row["seconds"] = timed(
                        device,
                        lambda req=req, folder=folder, workers=workers: g.run_generation(
                            req, folder, workers=workers
                        ),
                    )
                    row["summary"] = asdict(result)
                    tasks = [
                        t
                        for path in sorted(folder.glob("groups/**/*.zip"))
                        for t in g.load_group(path)
                    ]
                    hashes = sorted(tensor_hash(t) for t in tasks)
                    if reference is None:
                        reference = hashes
                    assert hashes == reference
                    row.update(
                        status="PASS" if result.completed == 8 else "REFUSED_OR_PARTIAL",
                        saved=len(tasks),
                        exact_serial_hashes=True,
                    )
                except Exception as error:
                    row.update(status="ERROR", error=str(error))
                finally:
                    signal.alarm(0)
                emit(row)
    (args.out / "completion.json").write_text(json.dumps({"seconds": time.monotonic() - started}))


if __name__ == "__main__":
    main()
