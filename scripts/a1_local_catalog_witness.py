"""Finite local lin/quad A1 capability witness; not a private source-catalog reproduction."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch
from a1_native_assembly import request

from r0.modules import generation as g
from r0.modules import priors as p


def scalar_witness(function):
    width = function.input_width
    rows = [[0.0] * width, *np.eye(width).tolist(), [0.25 * (i + 1) for i in range(width)]]
    expected = []
    for row in rows:
        if isinstance(function, p.FrozenLinearFunction):
            expected.append(
                [sum(a * b for a, b in zip(row, m, strict=True)) for m in function.matrix]
            )
        elif isinstance(function, p.FrozenQuadraticFunction):
            z = [row[i] for i in function.indices] + [1.0]
            expected.append(
                [
                    sum(z[i] * q[i][j] * z[j] for i in range(len(z)) for j in range(len(z)))
                    for q in function.matrices
                ]
            )
        else:
            raise ValueError(f"unexpected non-root family {function.version}")
    actual = p.evaluate_frozen_function(function, torch.tensor(rows, dtype=torch.float64)).numpy()
    error = float(np.max(np.abs(actual - np.asarray(expected))))
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
    return {
        "function": asdict(function),
        "inputs": rows,
        "scalar_outputs": expected,
        "max_error": error,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    manifest = {
        "version": "a1-local-lin-quad-witness-r0-v1",
        "catalog": "lin,quad",
        "mode": "local",
        "matrix_law": "gaussian",
        "rows": 32,
        "context_rows": 16,
        "cases": [
            {
                "id": i,
                "kind": kind,
                "construction_seed": 6100000 + i * 4,
                "episode_seed": 6200000 + i,
            }
            for i, kind in enumerate(
                [k for k in ("regression", "binary", "multiclass") for _ in range(4)]
            )
        ],
        "source_catalog_equivalence": "UNKNOWN_UNDISCLOSED",
        "training": "NOT_RUN",
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    outcomes = []
    for case in manifest["cases"]:
        row = {**case, "status": "PENDING"}
        try:
            _, template, _ = request(case["kind"])
            prior = p.JointFunctionPrior(
                functions="lin,quad", matrix=p.JointMatrixPrior(families=("gaussian",))
            )
            spec = replace(
                template.request,
                function_prior=prior,
                root_prior=replace(template.request.root_prior, function=prior),
                mode="local",
            )
            seed = case["construction_seed"]
            graph = p.sample_native_vector_graph(
                spec,
                named_rng=np.random.default_rng(seed),
                raw_rng=np.random.default_rng(seed + 1),
                calibration_rng=np.random.default_rng(seed + 2),
                fit_rng=np.random.default_rng(seed + 3),
            )
            graph.validate_replay()
            nodes = []
            for i, node in enumerate(graph.recipe.nodes):
                if graph.request.parents[i]:
                    nodes.append(
                        {
                            "node": i,
                            "owner": graph.mechanisms[i].operation,
                            "family": graph.mechanisms[i].family,
                            **scalar_witness(node.equation.function),
                        }
                    )
            run = g.RunRequest(
                graph.recipe,
                seed=case["episode_seed"],
                count=1,
                group_size=1,
                max_seconds=120,
                max_bytes=32000000,
            )
            directory = args.out / f"archive-{case['id']:02}"
            report = g.run_generation(run, directory)
            assert (report.completed, report.failed) == (1, 0)
            saved = next(g.load_group(next(directory.rglob("data-*.zip"))))
            with g.OnlineDatasetStream(run) as stream:
                online = next(stream)
                torch.testing.assert_close(saved.inputs, online.task.inputs, rtol=0, atol=0)
                torch.testing.assert_close(saved.targets, online.task.targets, rtol=0, atol=0)
                assert saved.recipe_json == online.task.recipe_json
                stream.acknowledge(online.task_id, used_for_training=False)
            replay = p.generate_task(
                p.recipe_from_dict(json.loads(saved.recipe_json)["recipe"]),
                seed=run.seed,
                task_id=0,
            )
            torch.testing.assert_close(saved.inputs, replay.inputs, rtol=0, atol=0)
            torch.testing.assert_close(saved.targets, replay.targets, rtol=0, atol=0)
            assert g.run_generation(run, directory).attempted == 0
            row.update(
                status="PASS",
                nodes=nodes,
                saved_online="PASS",
                decoded_replay="PASS",
                resume_attempts=0,
                construction_replay="PASS",
                source_task_id=saved.source_task_id,
            )
        except (ValueError, RuntimeError, AssertionError, MemoryError) as error:
            row.update(status="FAIL", error=repr(error))
        (args.out / f"case-{case['id']:02}.json").write_text(json.dumps(row, indent=2) + "\n")
        outcomes.append({k: row[k] for k in ("id", "kind", "status")})
    summary = {
        "requested": len(outcomes),
        "passed": sum(r["status"] == "PASS" for r in outcomes),
        "failed": sum(r["status"] == "FAIL" for r in outcomes),
        "pending": 0,
        "cases": outcomes,
        "scope": (
            "finite independently addressed local lin/quad catalog capability; "
            "no private TabAbax law or training claim"
        ),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))
    if summary["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
