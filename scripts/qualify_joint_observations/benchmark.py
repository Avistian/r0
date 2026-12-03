"""Bounded CPU size/concurrency measurements; fixed IDs, no training or extrapolated proof."""

import argparse
import hashlib
import json
import os
import platform
import resource
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

SHAPES = ((128, 8), (1024, 32), (8192, 64))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def fingerprint(task):
    digest = hashlib.sha256(task.source_task_id.encode())
    for key in ("inputs", "targets", "scores", "probabilities", "context_indices", "query_indices"):
        value = getattr(task, key)
        digest.update(key.encode())
        if value is not None:
            digest.update(str(value.dtype).encode())
            digest.update(str(tuple(value.shape)).encode())
            digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def cell(args):
    from r0.modules import generation as g
    from r0.modules import priors as p

    rows, features = SHAPES[args.shape]
    controls = p.LinearRecipe(
        rows=rows,
        features=features,
        context_rows=rows // 2,
        signal_features=8,
        active_features=8,
        noise_ratio=0.1,
    )
    recipe = (
        controls
        if args.family == "linear"
        else p.PolynomialRecipe(task=controls, degree=3, calibration_rows=256)
    )
    request = g.RunRequest(recipe, seed=31, count=4, max_seconds=90, max_bytes=64 * 1024**2)
    write(args.out / "request.json", asdict(request))
    before = resource.getrusage(resource.RUSAGE_SELF)
    wall_start = time.time()
    raw_start = time.clock_gettime(time.CLOCK_MONOTONIC_RAW)
    start = time.perf_counter()
    tasks = []
    with g.OnlineDatasetStream(request, workers=args.workers) as stream:
        for item in stream:
            tasks.append((item.task_id, item.task))
            stream.acknowledge(item.task_id, used_for_training=False)
        state = stream.state_dict()
    generation_seconds = time.perf_counter() - start
    generation_wall_seconds = time.time() - wall_start
    generation_raw_seconds = time.clock_gettime(time.CLOCK_MONOTONIC_RAW) - raw_start
    signatures = [fingerprint(task) for _, task in tasks]
    archive = args.out / "tasks.zip"
    start = time.perf_counter()
    g.save_group(archive, tasks, max_bytes=request.max_bytes)
    save_seconds = time.perf_counter() - start
    start = time.perf_counter()
    restored = list(g.load_group(archive))
    assert [fingerprint(task) for task in restored] == signatures
    load_seconds = time.perf_counter() - start
    after = resource.getrusage(resource.RUSAGE_SELF)
    assert state["acknowledged"] == 4
    assert state["trained"] == 0
    write(
        args.out / "result.json",
        {
            "status": "PASS",
            "family": args.family,
            "rows": rows,
            "features": features,
            "workers": args.workers,
            "ids": [i for i, _ in tasks],
            "seed": 31,
            "generation_yield_ack_seconds": generation_seconds,
            "generation_realtime_seconds": generation_wall_seconds,
            "generation_monotonic_raw_seconds": generation_raw_seconds,
            "save_seconds": save_seconds,
            "load_and_fingerprint_seconds": load_seconds,
            "generation_tasks_per_second": 4 / generation_seconds,
            "generation_rows_per_second": 4 * rows / generation_seconds,
            "generation_save_tasks_per_second": 4 / (generation_seconds + save_seconds),
            "cpu_user_seconds": after.ru_utime - before.ru_utime,
            "cpu_system_seconds": after.ru_stime - before.ru_stime,
            "process_peak_rss_kib": after.ru_maxrss,
            "pre_generation_peak_rss_kib": before.ru_maxrss,
            "rss_scope": "Linux process high-water mark: imports, threads, save/load",
            "archive_bytes": archive.stat().st_size,
            "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
            "task_fingerprints": signatures,
            "state": state,
            "source": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "caps": {"subprocess_seconds": 90, "archive_bytes": request.max_bytes, "task_ids": 4},
        },
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--family", choices=("linear", "polynomial"))
    parser.add_argument("--shape", type=int, choices=range(3))
    parser.add_argument("--workers", type=int, choices=(1, 2))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    if args.family is not None:
        cell(args)
        return
    records = []
    for family in ("linear", "polynomial"):
        for shape in range(3):
            for workers in (1, 2):
                folder = args.out / f"{family}-{shape}-w{workers}"
                command = [
                    sys.executable,
                    __file__,
                    "--out",
                    str(folder),
                    "--family",
                    family,
                    "--shape",
                    str(shape),
                    "--workers",
                    str(workers),
                ]
                started = time.perf_counter()
                try:
                    run = subprocess.run(
                        command,
                        capture_output=True,
                        text=True,
                        timeout=90,
                        env={
                            **os.environ,
                            "OMP_NUM_THREADS": "1",
                            "MKL_NUM_THREADS": "1",
                            "OPENBLAS_NUM_THREADS": "1",
                        },
                    )
                    (args.out / f"{folder.name}.log").write_text(run.stdout + run.stderr)
                    record = (
                        json.loads((folder / "result.json").read_text())
                        if run.returncode == 0
                        else {
                            "status": "FAILED",
                            "returncode": run.returncode,
                            "family": family,
                            "shape": shape,
                            "workers": workers,
                        }
                    )
                except subprocess.TimeoutExpired as error:
                    record = {
                        "status": "TIMEOUT",
                        "family": family,
                        "shape": shape,
                        "workers": workers,
                        "stderr": str(error.stderr),
                    }
                record["subprocess_wall_seconds"] = time.perf_counter() - started
                records.append(record)
                write(args.out / "results.json", records)
                print(family, shape, workers, record["status"], flush=True)
    for left, right in zip(records[::2], records[1::2], strict=True):
        if left["status"] == right["status"] == "PASS":
            assert left["task_fingerprints"] == right["task_fingerprints"]
    write(
        args.out / "summary.json",
        {
            "attempts": len(records),
            "passed": sum(r["status"] == "PASS" for r in records),
            "cross_worker_task_identity": "PASS"
            if all(r["status"] == "PASS" for r in records)
            else "INCOMPLETE",
            "trained": 0,
            "production_100m": "NOT_RUN",
            "retries": 0,
        },
    )

    raise SystemExit(any(r["status"] != "PASS" for r in records))


if __name__ == "__main__":
    main()
