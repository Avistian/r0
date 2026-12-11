"""Local CPU census of catalog families and supply strata, with exact replay fingerprints."""

import argparse
import cProfile
import hashlib
import importlib.util
import json
import platform
import pstats
import signal
import statistics
import time
from dataclasses import asdict, replace
from pathlib import Path

import torch

from r0.modules.delivery import build_manifest, content_digest
from r0.modules.generation import generate_requested_task, task_matches_request


def workload():
    location = Path(__file__).parent / "profile_generation/cases.py"
    spec = importlib.util.spec_from_file_location("family_cases", location)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    yield from module.cases()
    for spec in build_manifest().tasks:
        yield "supply/" + spec.stratum, spec.request, True


def timeout(_signal, _frame):
    raise TimeoutError("family diagnostic case time limit exceeded")


def runtime_digest():
    root = Path(__file__).resolve().parents[1] / "src"
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        digest.update(str(path.relative_to(root)).encode() + b"\0" + path.read_bytes())
    return digest.hexdigest()


def sample(request):
    started = time.perf_counter()
    item = generate_requested_task(request, request.start)
    generated = time.perf_counter()
    if not item.training_eligible or not task_matches_request(item.task, request):
        raise ValueError("task is not eligible or does not match the request")
    validated = time.perf_counter()
    task_hash = content_digest(item.task)
    hashed = time.perf_counter()
    episode = item.task.episode()
    prepared = time.perf_counter()
    return dict(
        task_id=request.start,
        producer_including_validation=generated - started,
        caller_validation_replay=validated - generated,
        hash=hashed - validated,
        episode=prepared - hashed,
        task_hash=task_hash,
        episode_hash=content_digest(episode),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seconds", type=float, default=1800)
    parser.add_argument("--contains", default="")
    args = parser.parse_args()
    if not 1 <= args.repeats <= 5 or not 0 < args.seconds <= 3600:
        parser.error("requires 1..5 repeats and at most 3600 seconds")
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    signal.signal(signal.SIGALRM, timeout)
    started = time.monotonic()
    requests = [(n, r, p) for n, r, p in workload() if args.contains in n]
    schedule = [dict(name=n, request=asdict(r), profile=p) for n, r, p in requests]
    encoded = json.dumps(schedule, sort_keys=True)
    (args.out / "schedule.json").write_text(encoded)
    environment = dict(
        revision=args.revision,
        runtime_sha256=runtime_digest(),
        harness_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        platform=platform.platform(),
        torch=torch.__version__,
        repeats=args.repeats,
        seconds=args.seconds,
        schedule_sha256=hashlib.sha256(encoded.encode()).hexdigest(),
        scope="CPU-only finite catalog census, not GPU capacity or all possible parameterizations",
    )
    (args.out / "environment.json").write_text(json.dumps(environment, indent=2))
    results = []
    stages = ("producer_including_validation", "caller_validation_replay", "hash", "episode")
    for index, (name, request, profile) in enumerate(requests):
        row = dict(name=name, samples=[], status="PASS", profile_status="NOT_REQUESTED")
        for repeat in range(args.repeats):
            task_id = request.start + repeat * 10000
            attempt = dict(task_id=task_id, status="NOT_RUN_AFTER_FAILURE")
            remaining = args.seconds - (time.monotonic() - started)
            if row["status"] == "PASS":
                try:
                    if remaining <= 0:
                        raise TimeoutError("total diagnostic time limit exceeded")
                    signal.setitimer(signal.ITIMER_REAL, min(30, remaining))
                    attempt.update(sample(replace(request, start=task_id)), status="PASS")
                except Exception as error:
                    attempt.update(
                        status="ERROR", error_type=type(error).__name__, error=str(error)
                    )
                    row["status"] = "ERROR"
                finally:
                    signal.setitimer(signal.ITIMER_REAL, 0)
            row["samples"].append(attempt)
        if row["status"] == "PASS":
            row["median"] = {
                key: statistics.median(s[key] for s in row["samples"]) for key in stages
            }
        if profile:
            row["profile_status"] = "NOT_RUN_AFTER_FAILURE"
            if row["status"] == "PASS":
                profiler = cProfile.Profile()
                try:
                    remaining = args.seconds - (time.monotonic() - started)
                    if remaining <= 0:
                        raise TimeoutError("total diagnostic time limit exceeded")
                    signal.setitimer(signal.ITIMER_REAL, min(40, remaining))
                    profiler.runcall(sample, request)
                    row["profile_status"] = "PASS"
                except Exception as error:
                    row.update(
                        profile_status="ERROR",
                        profile_error_type=type(error).__name__,
                        profile_error=str(error),
                    )
                finally:
                    signal.setitimer(signal.ITIMER_REAL, 0)
                    profiler.dump_stats(str(args.out / f"profile-{index:03d}.pstats"))
                stats = pstats.Stats(profiler).stats if profiler.getstats() else {}
                entries = [
                    dict(
                        file=k[0].split("/src/")[-1],
                        line=k[1],
                        function=k[2],
                        calls=v[1],
                        self_seconds=v[2],
                        cumulative_seconds=v[3],
                    )
                    for k, v in stats.items()
                ]
                row["profile_self_top"] = sorted(entries, key=lambda x: -x["self_seconds"])[:30]
                row["profile_cumulative_top"] = sorted(
                    entries, key=lambda x: -x["cumulative_seconds"]
                )[:30]
        results.append(row)
        (args.out / "report.json").write_text(
            json.dumps(
                dict(environment=environment, cases=results, seconds=time.monotonic() - started),
                indent=2,
            )
        )
        print(name, row["status"], row.get("median", row["samples"][-1]), flush=True)
    if runtime_digest() != environment["runtime_sha256"]:
        raise RuntimeError("runtime source changed during census; do not use its timings")


if __name__ == "__main__":
    main()
