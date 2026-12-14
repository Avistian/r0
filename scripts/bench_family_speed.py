"""Bounded local family census through the public generation and archive APIs."""

import argparse
import hashlib
import json
import os
import resource
import statistics
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any


def worker(case: dict[str, Any]) -> dict[str, Any]:
    from r0.modules import generation as g
    from r0.modules import priors as p

    started = time.monotonic()
    profile = case.get("production_profile", "original")
    if case["limits"] != "production" and profile != "original":
        raise ValueError("production profile requires production limits")
    catalog = (
        g.production_family_components(profile=profile)
        if case["limits"] == "production"
        else g.dataset_family_components()
    )
    entry = catalog[case["family"]]
    rows, features = case["rows"], case["features"]
    version = (
        "linear-production-v1" if rows > 20_000 and case["limits"] == "production" else "linear-v1"
    )
    if case.get("wide_linear") and features > 256:
        version = "linear-production-v2"
    if (
        case.get("row_chunked")
        and case["family"].startswith(("analytic/", "causal/", "network/"))
        and case["family"] != "analytic/gp"
    ):
        version = "linear-row-chunked-v1"
    if case.get("float32"):
        version = "linear-fp32-v1"
    request = g.dataset_family_request(
        task=p.LinearRecipe(version=version),
        shape=p.TabICLShapeOptions(
            min_features=features,
            max_features=features,
            max_seq_len=rows,
            min_train_size=0.5,
            max_train_size=0.5,
            version=(
                "tabicl-9530bd6-shape-large-rows-v1"
                if rows > 20_000
                else "tabicl-9530bd6-shape-options-v1"
            ),
        ),
        mechanism=entry["mechanism"],
        seed=case["seed"],
        count=1,
        causal_limits=p.CausalLimits(**entry.get("causal_limits", {})),
    )
    bound = time.monotonic()
    item = g.generate_requested_task(request, 0)
    generated = time.monotonic()
    task = item.task
    hashes = {}
    for name in (
        "inputs",
        "targets",
        "scores",
        "probabilities",
        "context_indices",
        "query_indices",
        "missing_mask",
    ):
        value = getattr(task, name)
        if value is not None:
            array = value.detach().cpu().contiguous().numpy()
            hashes[name] = {
                "sha256": hashlib.sha256(array.tobytes()).hexdigest(),
                "dtype": str(array.dtype),
                "shape": list(array.shape),
            }
    if case.get("float32"):
        for name, info in hashes.items():
            if info["dtype"].startswith("float") and info["dtype"] != "float32":
                raise RuntimeError(f"FP32 request widened {name} to {info['dtype']}")
    hashed = time.monotonic()
    archive: dict[str, Any] = {"status": "NOT_RUN"}
    if not case["hash_only"]:
        with tempfile.TemporaryDirectory(prefix="r0-family-bench-") as temporary:
            path = Path(temporary) / "task.zip"
            receipt = g.save_group(path, [(0, task)], max_bytes=case["rss_bytes"])
            with zipfile.ZipFile(path) as stream:
                members = {
                    member.filename: {
                        "bytes": member.file_size,
                        "sha256": hashlib.sha256(stream.read(member)).hexdigest(),
                    }
                    for member in stream.infolist()
                }
            archive = {"status": "COMPLETED", "bytes": receipt.size_bytes, "members": members}
    finished = time.monotonic()
    result = {
        **case,
        "status": "COMPLETED",
        "training_eligible": item.training_eligible,
        "actual_shape": list(task.inputs.shape),
        **({"task_version": version} if case.get("row_chunked") or case.get("float32") else {}),
        "array_hashes": hashes,
        "recipe_sha256": hashlib.sha256(task.recipe_json.encode()).hexdigest(),
        "source_task_id": task.source_task_id,
        "stage_seconds": {
            "request": bound - started,
            "generation_validation": generated - bound,
            "hash": hashed - generated,
            "archive": finished - hashed,
            "total_after_import": finished - started,
        },
        "memory_estimate": "NOT_MEASURED: public generation receipt has no aggregate estimate",
        "archive": archive,
    }
    if case["family"].startswith("graph/"):
        recipe = json.loads(task.recipe_json)["recipe"]
        admission = recipe.get("graph", {}).get("admission", {})
        if admission.get("version") in ("joint-graph-admission-v1", "joint-graph-admission-v2"):
            result["graph_admission"] = admission
            result["memory_estimate"] = "graph_admission.planned_working_bytes (joint graph only)"
    result["peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    return result


def run_case(case: dict[str, Any], timeout: float) -> dict[str, Any]:
    environment = {
        **os.environ,
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }
    started = time.monotonic()
    peak = 0
    status = "FAILED"
    with (
        tempfile.TemporaryFile(mode="w+") as stdout,
        tempfile.TemporaryFile(mode="w+") as stderr,
        subprocess.Popen(
            [sys.executable, __file__, "--worker", json.dumps(case)],
            stdout=stdout,
            stderr=stderr,
            env=environment,
        ) as process,
    ):
        while process.poll() is None:
            try:
                for line in Path(f"/proc/{process.pid}/status").read_text().splitlines():
                    if line.startswith("VmRSS:"):
                        peak = max(peak, int(line.split()[1]) * 1024)
            except FileNotFoundError:
                pass
            if peak > case["rss_bytes"]:
                status = "RSS_LIMIT"
                process.kill()
                break
            if time.monotonic() - started > timeout:
                status = "TIMEOUT"
                process.kill()
                break
            time.sleep(0.05)
        process.wait()
        stdout.seek(0)
        stderr.seek(0)
        output, error = stdout.read(), stderr.read()
        if process.returncode == 0:
            result = json.loads(output)
            result["process_seconds"] = time.monotonic() - started
            if result.get("peak_rss_bytes", 0) > case["rss_bytes"]:
                result["status"] = "RSS_LIMIT"
            return result
    return {
        **case,
        "status": status,
        "error": (error or output)[-8000:],
        "peak_rss_bytes": peak,
        "process_seconds": time.monotonic() - started,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    families = parser.add_mutually_exclusive_group()
    families.add_argument(
        "--families", default="graph/lin,graph/tree,graph/em,graph/motif,graph/mlp"
    )
    families.add_argument("--all-families", action="store_true")
    parser.add_argument(
        "--production-profile",
        choices=("original", "calibrated-graph-v1", "bounded-fanin-v1", "mitra-fit128-v1"),
        default="original",
    )
    parser.add_argument("--sizes", help="Comma separated rows x features, e.g. 256x16,1024x64")
    parser.add_argument(
        "--row-chunked",
        action="store_true",
        help="Opt into analytic, causal and network row blocks",
    )
    parser.add_argument("--rows", type=int, default=1024)
    parser.add_argument("--features", type=int, default=64)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--seed-start", type=int, default=173)
    parser.add_argument("--limits", choices=("default", "production"), default="default")
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--rss-mib", type=int, default=4096)
    parser.add_argument(
        "--wide-linear", action="store_true", help="Use linear-production-v2 above 256 features"
    )
    parser.add_argument(
        "--float32", action="store_true", help="Use the linear-fp32-v1 task profile"
    )
    parser.add_argument("--hash-only", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.worker:
        case = json.loads(args.worker)
        try:
            result = worker(case)
        except Exception as error:
            result = {
                **case,
                "status": "REFUSED" if isinstance(error, ValueError) else "ERROR",
                "error": f"{type(error).__name__}: {error}",
                "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            }
        print(json.dumps(result, sort_keys=True))
        return
    if args.production_profile != "original" and args.limits != "production":
        parser.error("--production-profile requires --limits production")
    if args.out is None or min(args.seeds, args.timeout, args.rss_mib) <= 0:
        parser.error("--out and positive seeds, timeout, RSS cap are required")
    from r0.modules import generation as g

    catalog = g.dataset_family_components()
    names = list(catalog) if args.all_families else args.families.split(",")
    if set(names) - catalog.keys():
        parser.error(f"unknown families: {sorted(set(names) - catalog.keys())}")
    sizes = (
        [tuple(map(int, size.split("x"))) for size in args.sizes.split(",")]
        if args.sizes
        else [(args.rows, args.features)]
    )
    if any(len(size) != 2 or min(size) < 2 for size in sizes):
        parser.error("sizes require rows and features >= 2")
    tree_digest = hashlib.sha256()
    root = Path(__file__).resolve().parents[1]
    for path in sorted((root / "src").rglob("*.py")):
        tree_digest.update(str(path.relative_to(root)).encode() + b"\0" + path.read_bytes())
    report: dict[str, Any] = {
        "version": "family-speed-v1",
        "source_head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "source_diff_sha256": hashlib.sha256(
            subprocess.check_output(["git", "diff", "HEAD"])
        ).hexdigest(),
        "python_source_tree_sha256": tree_digest.hexdigest(),
        "benchmark_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "python": sys.version,
        "limits": args.limits,
        "threads": 1,
        "rss_cap_semantics": "Linux /proc polling at 50ms; transient overshoot possible",
        "cases": [],
        "summary": [],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    controls = (
        {"production_profile": args.production_profile}
        if args.production_profile != "original"
        else {}
    )
    for name in names:
        for rows, features in sizes:
            results: list[dict[str, Any]] = []
            for seed in range(args.seed_start, args.seed_start + args.seeds):
                case = dict(
                    **controls,
                    family=name,
                    **({"row_chunked": True} if args.row_chunked else {}),
                    rows=rows,
                    features=features,
                    seed=seed,
                    limits=args.limits,
                    hash_only=args.hash_only,
                    rss_bytes=args.rss_mib * 1024**2,
                )
                if args.wide_linear and features > 256:
                    case["wide_linear"] = True
                if args.float32:
                    case["float32"] = True
                result = run_case(case, args.timeout)
                results.append(result)
                report["cases"].append(result)
                args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
                print(f"{name} {rows}x{features} seed={seed}: {result['status']}", flush=True)
            times = sorted(
                r["stage_seconds"]["generation_validation"]
                for r in results
                if r["status"] == "COMPLETED"
            )
            report["summary"].append(
                {
                    "family": name,
                    "rows": rows,
                    "features": features,
                    "completed": len(times),
                    "attempted": len(results),
                    "median_seconds": statistics.median(times) if times else None,
                    "p95_seconds": times[min(len(times) - 1, (95 * len(times) + 99) // 100 - 1)]
                    if times
                    else None,
                    "timing_scope": "generation plus full validation; successful cases only",
                }
            )
            args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
