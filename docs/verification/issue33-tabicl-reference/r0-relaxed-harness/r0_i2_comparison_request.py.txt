"""Author a public typed I2 request for an explicitly partial upstream comparison.

This describes a candidate; it does not generate data or change production laws.
No upstream implementation is imported or copied. Feature category cardinalities
are explicit inputs because the public I2 request has no native outer type law.
"""

import argparse
import hashlib
import json
import resource
import sys
import time
from dataclasses import asdict
from pathlib import Path

from tabicl_reference_validation import class_coverage, output_errors

BUDGET_OPTIONS = {
    "r0-parameters": 8_000_000,
    "r0-working-mib": 4096,
    "r0-raw-numbers": 8_000_000,
    "r0-raw-working-mib": 2048,
}


def budget_values(args: argparse.Namespace) -> dict[str, int]:
    return {name: getattr(args, name.replace("-", "_")) for name in BUDGET_OPTIONS}


def source_identity(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted((root / "src").rglob("*.py")):
        digest.update(path.relative_to(root).as_posix().encode() + b"\0" + path.read_bytes())
    return digest.hexdigest()


def make_request(
    *,
    rows: int,
    cardinalities: tuple[int, ...],
    classification: bool,
    parameters: int = 8_000_000,
    working_bytes: int = 4 * 1024**3,
    raw_numbers: int = 8_000_000,
    raw_working_bytes: int = 2 * 1024**3,
):
    from r0.modules import priors as p

    if rows < 16 or not cardinalities or any(n < 0 or n == 1 for n in cardinalities):
        raise ValueError("requires rows >=16 and cardinalities zero or >=2")
    limits = p.CausalLimits(parameters=parameters, working_bytes=working_bytes)
    raw_limits = p.RawDrawLimits(numbers=raw_numbers, working_bytes=raw_working_bytes)
    proposals = p.I2GraphProposalRequest(
        min_nodes=2,
        max_nodes=32,
        groups=(p.FeatureGroup("x", len(cardinalities)), p.FeatureGroup("y", 1)),
        filter_unpredictable_graphs=True,
        limits=limits,
        raw_limits=raw_limits,
    )
    function = p.JointFunctionPrior()
    root = p.JointRootPrior(function=function)
    pipeline = p.JointPipelinePrior(
        gaussian_noise=False,
        scalarization="source-weight-batches-v1",
        converter=p.JointNumericalConverterPrior(
            allow_activation=False,
            allow_kumaraswamy=True,
            disallow_target_warping=False,
            variant="historical-tuple",
        ),
    )
    geometry = p.ConvertedGraphRequest(
        p.CauchyGraphPrior(32, 0.0),
        tuple(tuple(str(i) for i in range(n)) for n in cardinalities),
        ("0", "1") if classification else (),
        rows=rows,
        context_rows=rows // 2,
        calibration_rows=rows,
        root_prior=root,
        function_prior=function,
        pipeline_prior=pipeline,
        converter_prior=p.CategoricalConverterPrior(
            function=function,
            embeddings=root,
            scalarization="source-weight-batches-v1",
            version="independent-category-converter-source-logits-prior-v1",
        ),
        composition=p.ParentCompositionPrior(source="tabiclv2"),
        limits=limits,
        raw_limits=raw_limits,
    )
    return p.I2TypedBatchRequest(p.I2ConvertedGeometryRequest(proposals, geometry))


def run_worker(args: argparse.Namespace) -> int:
    """Called only by the bounded reference supervisor; includes public validation."""
    sys.path.insert(0, str(args.r0_checkout / "src"))
    report = {
        "status": "STARTING",
        "seed": args.seed,
        "task": args.task,
        "requested_rows": args.rows,
        "requested_features": args.features,
        "requested_cardinalities": args.cardinalities or [0] * args.features,
        "graph_filter": True,
        "graph_node_bounds": [2, 32],
        "declared_admission_budgets": budget_values(args),
    }

    def persist():
        pending = args.worker_output.with_suffix(".pending")
        pending.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        pending.replace(args.worker_output)

    persist()
    started = time.perf_counter()
    try:
        import numpy as np
        import torch

        from r0.modules import priors as p

        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        cardinalities = tuple(args.cardinalities or [0] * args.features)
        request = make_request(
            rows=args.rows,
            cardinalities=cardinalities,
            classification=args.task == "classification",
            parameters=args.r0_parameters,
            working_bytes=args.r0_working_mib * 1024**2,
            raw_numbers=args.r0_raw_numbers,
            raw_working_bytes=args.r0_raw_working_mib * 1024**2,
        )
        streams = [np.random.default_rng(s) for s in np.random.SeedSequence(args.seed).spawn(4)]
        report.update(
            status="GENERATING",
            request=asdict(request),
            setup_seconds=time.perf_counter() - started,
            rng_protocol="SeedSequence(seed).spawn(4): named, raw, calibration, fit; task_id=0",
            native_filter="NO_PUBLIC_I2_HOOK",
            native_postprocess="NO_PUBLIC_I2_HOOK",
            feature_cardinalities=cardinalities,
            versions={"numpy": np.__version__, "torch": str(torch.__version__)},
            module_files={"priors": p.__file__, "numpy": np.__file__, "torch": torch.__file__},
        )
        persist()
        wall, cpu = time.perf_counter(), time.process_time()
        try:
            recipe = p.sample_i2_typed_batch(
                request,
                seed=args.seed,
                task_id=0,
                named_rng=streams[0],
                raw_rng=streams[1],
                calibration_rng=streams[2],
                fit_rng=streams[3],
            )
            report["sample_seconds"] = time.perf_counter() - wall
            report["graph_proposals"] = len(recipe.proposals.proposals)
            task = p.generate_task(recipe, seed=args.seed, task_id=0)
        finally:
            report.update(
                generation_wall_seconds=time.perf_counter() - wall,
                generation_cpu_seconds=time.process_time() - cpu,
            )
        X, y = task.inputs, task.targets
        report.update(
            status="ACCEPTED",
            shape=list(X.shape),
            target_shape=list(y.shape),
            dtype=str(X.dtype),
            lengths=[len(X)],
            train_sizes=[len(task.context_indices)],
            active_features=int(torch.count_nonzero(torch.any(X[0] != X, dim=0))),
            target_unique=int(torch.unique(y).numel()),
            finite=bool(torch.isfinite(X).all() and torch.isfinite(y).all()),
            arrays_sha256=hashlib.sha256(X.numpy().tobytes() + y.numpy().tobytes()).hexdigest(),
            source_task_id=task.source_task_id,
        )
        report["learning_quality"] = "NOT_MEASURED"
        if args.task == "classification":
            report["class_coverage"] = class_coverage(
                y, task.context_indices, task.query_indices, len(task.classes)
            )
    except Exception as exc:
        report.update(status="ERROR", error_type=type(exc).__name__, error=str(exc))
    if report["status"] == "ACCEPTED":
        errors = output_errors(report, rows=args.rows, features=args.features, official=False)
        if errors:
            report.update(status="INVALID_OUTPUT", qualification_errors=errors)
    report["worker_seconds"] = time.perf_counter() - started
    report["peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    persist()
    return 0 if report["status"] == "ACCEPTED" else 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=1024)
    parser.add_argument("--features", type=int, default=64)
    parser.add_argument("--task", choices=("regression", "classification"), required=True)
    parser.add_argument("--cardinalities", type=int, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cardinalities = tuple(args.cardinalities or [0] * args.features)
    if len(cardinalities) != args.features:
        parser.error("provide exactly one cardinality per requested feature")
    request = make_request(
        rows=args.rows, cardinalities=cardinalities, classification=args.task == "classification"
    )
    result = {
        "status": "REQUEST_CONSTRUCTED_GENERATION_NOT_RUN",
        "request": asdict(request),
        "feature_cardinalities": cardinalities,
        "public_entrypoints": ["sample_i2_typed_batch", "generate_task"],
        "differences": [
            "Explicit feature schema, no public native categorical-size outer law",
            "No public I2 empirical ExtraTrees filter or class-split postprocess hook",
            "float64 arrays, distinct named/raw/calibration/fit RNG streams",
            "Finite proposal/resource caps; failures must remain in evidence",
            "Full custody validation and retained replay records add work",
        ],
    }
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(args.out)


if __name__ == "__main__":
    main()
