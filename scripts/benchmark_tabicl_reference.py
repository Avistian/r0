"""Measure an unmodified, pinned official TabICLv2 prior in an existing environment.

No package installation, fetching, model loading, or upstream edits. Each seed runs
in a fresh CPU subprocess. Timings cover public get_batch(), including all native
retry/filter work; imports and constructor setup are reported separately. Optional
cProfile runs are diagnostic only and must not be used for speed comparisons.
"""

import argparse
import hashlib
import json
import os
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path

from r0_i2_comparison_request import BUDGET_OPTIONS, budget_values
from tabicl_reference_validation import (
    class_coverage,
    output_errors,
    schema_alignment,
    snapshot_harness,
)

PIN = "5cbfd7911897f727e858bafab0ebc4eca513a97c"
THREAD_ENV = {
    "CUDA_VISIBLE_DEVICES": "",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "PYTHONDONTWRITEBYTECODE": "1",
    "PYTHONHASHSEED": "0",
}


def write(path: Path, value: object) -> None:
    pending = path.with_suffix(".pending")
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


def block_network(event: str, _args: object) -> None:
    if event in {"socket.connect", "socket.getaddrinfo", "socket.bind"}:
        raise RuntimeError("Network disabled for reference generation")


def worker(args: argparse.Namespace) -> int:
    # Applied before third-party imports; numerical library settings are also
    # inherited from the supervisor before the interpreter starts.
    sys.addaudithook(block_network)
    if args.r0_checkout:
        from r0_i2_comparison_request import run_worker

        return run_worker(args)
    sys.path.insert(0, str(args.checkout / "src"))
    report = {
        "status": "STARTING",
        "seed": args.seed,
        "task": args.task,
        "requested_rows": args.rows,
        "requested_features": 100 if args.protocol == "stage1" else args.features,
        "requested_protocol": args.protocol,
        "dataset_filter": args.dataset_filter,
        "graph_filter": True,
        "graph_node_bounds": [2, 32],
    }
    write(args.worker_output, report)
    started = time.perf_counter()
    try:
        import cProfile
        import importlib.metadata
        import pstats
        import random

        import numpy as np
        import torch
        from tabicl.prior import PriorDataset
        from tabicl.prior.graph_lib._config import PriorConfig

        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        random.seed(args.seed)
        # The pinned upstream prior consumes NumPy's legacy global stream.
        np.random.seed(args.seed)  # noqa: NPY002
        torch.manual_seed(args.seed)
        native = args.protocol == "stage1"
        config = PriorConfig(
            filter_unpredictable_graphs=True,
            filter_unpredictable_datasets=args.dataset_filter,
            min_n_nodes=2,
            max_n_nodes=32,
        )
        settings = {
            "regression": args.task == "regression",
            "prior_type": "graph_scm",
            "batch_size": 1,
            "batch_size_per_gp": 1,
            "min_features": 1 if native else args.features,
            "max_features": 100 if native else args.features,
            "max_classes": 10 if native else 2,
            "max_seq_len": args.rows,
            "min_train_size": 0.3 if native else 0.5,
            "max_train_size": 0.9 if native else 0.5,
            "seq_len_per_gp": False,
            "n_jobs": 1,
            "num_threads_per_generate": 1,
            "device": "cpu",
        }
        prior = PriorDataset(config=config, **settings)
        # Official CPU-only XGBoost wheels expose the same xgboost module under
        # the xgboost-cpu distribution name.
        try:
            importlib.metadata.version("xgboost")
            xgboost_distribution = "xgboost"
        except importlib.metadata.PackageNotFoundError:
            xgboost_distribution = "xgboost-cpu"
        report.update(
            status="GENERATING",
            settings=settings,
            prior_config=vars(config),
            setup_seconds=time.perf_counter() - started,
            versions={
                name: importlib.metadata.version(name)
                for name in (
                    "torch",
                    "numpy",
                    "scipy",
                    "scikit-learn",
                    "einops",
                    "psutil",
                    xgboost_distribution,
                )
            },
            python_path=sys.path,
            module_files={
                name: str(sys.modules[name].__file__)
                for name in (
                    "tabicl",
                    "numpy",
                    "torch",
                    "sklearn",
                    "scipy",
                    "einops",
                    "psutil",
                    "xgboost",
                )
            },
        )
        write(args.worker_output, report)
        profiler = cProfile.Profile() if args.profile else None
        schemas = []

        def capture(frame, event, value):
            if (
                event == "return"
                and value is not None
                and frame.f_code.co_name == "sample_categorical_sizes"
                and frame.f_code.co_filename
                == str(args.checkout / "src/tabicl/prior/graph_lib/_properties.py")
            ):
                schemas.append([int(item) for item in value])

        wall, cpu = time.perf_counter(), time.process_time()
        if args.capture_schema:
            sys.setprofile(capture)
        if profiler:
            profiler.enable()
        try:
            X, y, d, lengths, train_sizes = prior.get_batch()
        finally:
            if args.capture_schema:
                sys.setprofile(None)
                report["proposed_feature_cardinalities"] = schemas
                report["accepted_feature_cardinalities"] = schemas[-1] if schemas else None
            if profiler:
                profiler.disable()
            report.update(
                generation_wall_seconds=time.perf_counter() - wall,
                generation_cpu_seconds=time.process_time() - cpu,
            )
        report.update(
            status="ACCEPTED",
            shape=list(X.shape),
            target_shape=list(y.shape),
            dtype=str(X.dtype),
            active_features=d.tolist(),
            lengths=lengths.tolist(),
            train_sizes=train_sizes.tolist(),
            target_unique=int(torch.unique(y).numel()),
            finite=bool(torch.isfinite(X).all() and torch.isfinite(y).all()),
            arrays_sha256=hashlib.sha256(
                X.detach().cpu().contiguous().numpy().tobytes()
                + y.detach().cpu().contiguous().numpy().tobytes()
            ).hexdigest(),
        )
        report["learning_quality"] = "NOT_MEASURED"
        if args.task == "classification":
            split = int(train_sizes[0])
            report["class_coverage"] = class_coverage(
                y[0],
                slice(0, split),
                slice(split, args.rows),
                2 if not native else int(y.max()) + 1,
            )
            report["class_count_source"] = "fixed binary" if not native else "inferred from labels"
        if profiler:
            stats = pstats.Stats(profiler)
            report["diagnostic_calls"] = [
                {
                    "file": str(Path(file).relative_to(args.checkout)),
                    "line": line,
                    "function": name,
                    "primitive_calls": values[0],
                    "calls": values[1],
                    "self_seconds": values[2],
                    "inclusive_seconds": values[3],
                }
                for (file, line, name), values in sorted(stats.stats.items())
                if file.startswith(str(args.checkout / "src"))
            ]
    except Exception as exc:
        report.update(status="ERROR", error_type=type(exc).__name__, error=str(exc))
    if report["status"] == "ACCEPTED":
        errors = output_errors(
            report,
            rows=args.rows,
            features=100 if args.protocol == "stage1" else args.features,
            official=True,
        )
        if errors:
            report.update(status="INVALID_OUTPUT", qualification_errors=errors)
    report["worker_seconds"] = time.perf_counter() - started
    report["peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    write(args.worker_output, report)
    return 0 if report["status"] == "ACCEPTED" else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--protocol", choices=("fixed", "stage1"), default="fixed")
    parser.add_argument("--task", choices=("regression", "classification"), required=True)
    parser.add_argument("--rows", type=int, default=1024)
    parser.add_argument("--features", type=int, default=64)
    parser.add_argument("--seeds", type=int, nargs="+", default=[173, 174, 175])
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--rss-mib", type=int, default=4096)
    parser.add_argument("--dependency-provenance", type=Path)
    parser.add_argument("--r0-checkout", type=Path)
    parser.add_argument("--cardinalities", type=int, nargs="+")
    parser.add_argument("--schema-report", type=Path)
    parser.add_argument("--schema-reference", type=Path)
    parser.add_argument("--capture-schema", action="store_true")
    parser.add_argument("--dataset-filter", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--seed", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--worker-output", type=Path, help=argparse.SUPPRESS)
    for option, default in BUDGET_OPTIONS.items():
        parser.add_argument("--" + option, type=int, default=default)
    args = parser.parse_args()
    args.checkout = args.checkout.resolve()
    if args.r0_checkout:
        args.r0_checkout = args.r0_checkout.resolve()
    if args.capture_schema and args.profile:
        parser.error("schema tracing and cProfile require separate diagnostic runs")
    if args.r0_checkout and (args.profile or args.capture_schema or args.protocol != "fixed"):
        parser.error("r0 typed I2 supports fixed requests, without official tracing")
    if bool(args.schema_report) != bool(args.schema_reference) or (
        args.schema_report and not args.r0_checkout
    ):
        parser.error("schema alignment requires r0 and both traced/reference reports")
    if args.rows < 2 or args.features < 2 or args.timeout <= 0 or args.rss_mib <= 0:
        parser.error("rows/features >=2 and positive timeout required")
    if any(value <= 0 for value in budget_values(args).values()):
        parser.error("declared r0 admission budgets must be positive")
    if any(not 0 <= seed < 2**32 for seed in args.seeds):
        parser.error("seeds must fit NumPy's unsigned 32-bit seed range")
    if args.worker_output:
        return worker(args)
    head = subprocess.check_output(
        ["git", "-C", str(args.checkout), "rev-parse", "HEAD"], text=True
    ).strip()
    dirty = subprocess.check_output(
        ["git", "-C", str(args.checkout), "status", "--porcelain"], text=True
    ).strip()
    if head != PIN or dirty:
        parser.error(f"requires clean pinned official checkout {PIN}")
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=False)
    report = {
        "status": "RUNNING",
        "source_commit": head,
        "source_checkout": str(args.checkout),
        "python_executable": sys.executable,
        "python": sys.version,
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "harness_files_sha256": snapshot_harness(Path(__file__), args.out),
        "protocol": args.protocol,
        "task": args.task,
        "requested_rows": args.rows,
        "requested_features": 100 if args.protocol == "stage1" else args.features,
        "seeds": args.seeds,
        "environment": THREAD_ENV,
        "profile_diagnostic_only": args.profile,
        "schema_diagnostic_only": args.capture_schema,
        "schema_trace_target": "src/tabicl/prior/graph_lib/_properties.py:sample_categorical_sizes",
        "implementation": "r0-public-typed-i2" if args.r0_checkout else "official-tabicl",
        "dataset_filter": args.dataset_filter if not args.r0_checkout else "NO_PUBLIC_I2_HOOK",
        "worker_timeout_includes_setup_seconds": args.timeout,
        "rss_limit_bytes": args.rss_mib * 1024**2,
        "rss_cap_semantics": "Linux /proc polling at 50ms; transient overshoot possible",
        "dependency_provenance": (
            json.loads(args.dependency_provenance.read_text())
            if args.dependency_provenance
            else None
        ),
        "timing_boundary": "public get_batch including native retry, filter and batch assembly",
        "network_policy": "Python socket audit blocked; Hugging Face offline; no model loading",
        "attempt_counts": (
            "diagnostic_calls only with --profile; all attempts included in wall time"
        ),
        "scope": "Single-dataset batch. Fixed requests use binary classification and 50% train; "
        "stage1 uses native feature/class/split laws but batch size one. Active columns may be "
        "fewer than requested. Native float32; not identical to r0 geometry's law or float64.",
        "results": [],
    }
    if args.r0_checkout:
        from r0_i2_comparison_request import source_identity

        report["r0_source_sha256"] = source_identity(args.r0_checkout)
        report["r0_declared_admission_budgets"] = budget_values(args)
        report["r0_source_checkout"] = str(args.r0_checkout)
        report["r0_head"] = subprocess.check_output(
            ["git", "-C", str(args.r0_checkout), "rev-parse", "HEAD"], text=True
        ).strip()
        report["r0_worker_sha256"] = hashlib.sha256(
            Path(__file__).with_name("r0_i2_comparison_request.py").read_bytes()
        ).hexdigest()
        report["timing_boundary"] = "public sample_i2_typed_batch + generate_task incl custody/JSON"
        report["scope"] = "Partial typed-I2 alignment; see request differences in protocol document"
    schemas = {}
    if args.schema_report:
        schemas, report["schema_alignment"] = schema_alignment(
            args.schema_report,
            args.schema_reference,
            task=args.task,
            seeds=args.seeds,
            rows=args.rows,
            features=args.features,
            pin=PIN,
        )
    write(args.out / "report.json", report)
    env = {**os.environ, **THREAD_ENV}
    for seed in args.seeds:
        path = args.out / f"seed-{seed}-{len(report['results'])}.json"
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--checkout",
            str(args.checkout),
            "--out",
            str(args.out),
            "--protocol",
            args.protocol,
            "--task",
            args.task,
            "--rows",
            str(args.rows),
            "--features",
            str(args.features),
            "--seed",
            str(seed),
            "--worker-output",
            str(path),
        ]
        if args.profile:
            command.append("--profile")
        if args.capture_schema:
            command.append("--capture-schema")
        if not args.dataset_filter:
            command.append("--no-dataset-filter")
        if args.r0_checkout:
            command.extend(["--r0-checkout", str(args.r0_checkout)])
            for option, value in budget_values(args).items():
                command.extend(["--" + option, str(value)])
        cardinalities = args.cardinalities
        if args.schema_report:
            cardinalities = schemas[seed]
        if cardinalities:
            if len(cardinalities) != args.features:
                parser.error("schema must contain one cardinality per requested feature")
            command.extend(["--cardinalities", *map(str, cardinalities)])
        began = time.perf_counter()
        stopped, peak = None, 0
        with (
            path.with_suffix(".log").open("w") as log,
            subprocess.Popen(command, env=env, stdout=log, stderr=log) as process,
        ):
            while process.poll() is None:
                try:
                    for line in Path(f"/proc/{process.pid}/status").read_text().splitlines():
                        if line.startswith("VmRSS:"):
                            peak = max(peak, int(line.split()[1]) * 1024)
                except FileNotFoundError:
                    pass
                if peak > report["rss_limit_bytes"]:
                    stopped = "RSS_LIMIT"
                elif time.perf_counter() - began > args.timeout:
                    stopped = "TIMEOUT"
                if stopped:
                    process.kill()
                    break
                time.sleep(0.05)
            exit_code = process.wait()
        result = json.loads(path.read_text()) if path.exists() else {"status": "WORKER_FAILED"}
        result.update(seed=seed, exit_code=exit_code, process_seconds=time.perf_counter() - began)
        if exit_code != 0 and result["status"] == "ACCEPTED":
            result.update(status="WORKER_FAILED", error="accepted receipt with unsuccessful exit")
        result["peak_rss_bytes"] = max(peak, result.get("peak_rss_bytes", 0))
        if result["peak_rss_bytes"] > report["rss_limit_bytes"]:
            stopped = "RSS_LIMIT"
        if stopped:
            result.update(status=stopped, elapsed_is_censored=True)
        report["results"].append(result)
        write(args.out / "report.json", report)
    report["source_head_after"] = subprocess.check_output(
        ["git", "-C", str(args.checkout), "rev-parse", "HEAD"], text=True
    ).strip()
    report["source_dirty_after"] = subprocess.check_output(
        ["git", "-C", str(args.checkout), "status", "--porcelain"], text=True
    ).strip()
    report["status"] = (
        "COMPLETED"
        if all(row["status"] == "ACCEPTED" for row in report["results"])
        else "INCOMPLETE"
    )
    if report["source_head_after"] != PIN or report["source_dirty_after"]:
        report["status"] = "SOURCE_CHANGED"
    if args.r0_checkout:
        report["r0_source_sha256_after"] = source_identity(args.r0_checkout)
        if report["r0_source_sha256"] != report["r0_source_sha256_after"]:
            report["status"] = "SOURCE_CHANGED"
    write(args.out / "report.json", report)
    print(f"{report['status']}: {args.out / 'report.json'}")
    return 0 if report["status"] == "COMPLETED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
