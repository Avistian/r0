"""Paired exact-GP implementation timing; run from the repository root.

First save the baseline kernel source using the revision documented in the README.
The baseline functions execute with the current public recipe classes, preserving
class identity. Only kernel implementation functions differ between fresh workers.
"""

import argparse
import ast
import hashlib
import json
import os
import runpy
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-source", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--variant", choices=("before", "after"))
    args = parser.parse_args()
    if args.variant:
        from r0.modules.priors.lib import exact_gp, kernels

        if args.variant == "before":
            tree = ast.parse(args.baseline_source.read_text())
            functions: list[ast.stmt] = [
                node
                for node in tree.body
                if isinstance(node, ast.FunctionDef)
                and node.name in ("kernel_covariance", "_gibbs_log_covariance")
            ]
            namespace = dict(vars(kernels))
            exec(
                compile(
                    ast.Module(body=functions, type_ignores=[]), str(args.baseline_source), "exec"
                ),
                namespace,
            )
            exact_gp.kernel_covariance = namespace["kernel_covariance"]
        worker = runpy.run_path("scripts/bench_family_speed.py")["worker"]

        print(
            json.dumps(
                worker(
                    {
                        "family": "analytic/gp",
                        "rows": 1024,
                        "features": 64,
                        "seed": 173,
                        "limits": "production",
                        "hash_only": True,
                        "rss_bytes": 4 * 2**30,
                    }
                )
            )
        )
        return
    if args.out is None or args.out.exists():
        parser.error("--out must name a fresh result file")
    environment = {
        **os.environ,
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }
    results: list[dict[str, Any]] = []
    for repeat, order in enumerate((("before", "after"), ("after", "before"), ("before", "after"))):
        for variant in order:
            process = subprocess.run(
                [
                    sys.executable,
                    __file__,
                    "--baseline-source",
                    str(args.baseline_source),
                    "--variant",
                    variant,
                ],
                env=environment,
                capture_output=True,
                text=True,
                check=True,
            )
            result = json.loads(process.stdout)
            result.update(variant=variant, repeat=repeat)
            results.append(result)
            print(repeat, variant, result["stage_seconds"]["generation_validation"], flush=True)
    current = Path("src/r0/modules/priors/lib/kernels.py")
    summary = {
        "baseline_source_sha256": hashlib.sha256(args.baseline_source.read_bytes()).hexdigest(),
        "candidate_source_sha256": hashlib.sha256(current.read_bytes()).hexdigest(),
        "results": results,
        "median_seconds": {
            variant: statistics.median(
                r["stage_seconds"]["generation_validation"]
                for r in results
                if r["variant"] == variant
            )
            for variant in ("before", "after")
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
