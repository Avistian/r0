"""Named finite LimiX capability profile with scalar graph and observation equations."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from r0.modules import generation as g
from r0.modules import priors as p


def recipe(reducer):
    identity = p.FrozenLinearFunction(((1.0,),))
    nodes = (
        p.FunctionalCausalNode((), identity, p.JointRootBase("uniform", 1)),
        p.FunctionalCausalNode((0,), p.FrozenLinearFunction(((2.0,),))),
        p.FunctionalCausalNode(
            (0,), p.FrozenQuadraticFunction(1, (0,), (((1.0, 0.0), (0.0, 1.0)),))
        ),
        p.FunctionalCausalNode(
            (1, 2),
            p.FrozenParentFunction(
                (identity, identity), reducer, weights=(0.25, 0.75) if reducer == "weighted" else ()
            ),
        ),
    )
    return p.FunctionalCausalRecipe(
        p.LinearRecipe(rows=32, context_rows=16, features=1, active_features=1, signal_features=1),
        nodes,
        ((0, 0),),
        ((3, 0),),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    cases = [
        {"id": i, "reducer": r, "seed": 6300000 + i}
        for i, r in enumerate([r for r in ("mean", "weighted", "product") for _ in range(2)])
    ]
    stages = (
        p.MeasurementStage("affine", (0,), (("scale", 2.0), ("shift", 1.0))),
        p.MeasurementStage("signed-log1p", (0,)),
    )
    observation = g.OrderedObservationRequest.from_sequence(
        p.ObservationSequence((p.MeasurementObservationStage(stages),))
    )
    manifest = {
        "profile": "limix-fork-collider-r0-v1",
        "cases": cases,
        "recipes": {r: asdict(recipe(r)) for r in ("mean", "weighted", "product")},
        "observation": asdict(observation),
        "source_laws": "authored finite constants; no LimiX mixture or unnamed catalogs inferred",
        "training": "NOT_RUN",
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    summary = []
    for case in cases:
        row = {**case, "status": "PENDING"}
        try:
            run = g.RunRequest(
                recipe(case["reducer"]),
                seed=case["seed"],
                count=1,
                group_size=1,
                max_seconds=120,
                max_bytes=16000000,
                observation=observation,
            )
            directory = args.out / f"archive-{case['id']:02}"
            report = g.run_generation(run, directory)
            assert (report.completed, report.failed) == (1, 0)
            saved = next(g.load_group(next(directory.rglob("data-*.zip"))))
            assert saved.observation_truth is not None
            h = saved.observation_truth.raw_inputs[:, 0].numpy()
            left, right = 2 * h, h * h + 1
            expected = (
                (left + right) / 2
                if case["reducer"] == "mean"
                else 0.25 * left + 0.75 * right
                if case["reducer"] == "weighted"
                else left * right
            )
            transformed = np.sign(2 * h + 1) * np.log1p(np.abs(2 * h + 1))
            np.testing.assert_allclose(saved.scores[:, 0].numpy(), expected, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(
                saved.inputs[:, 0].numpy(), transformed, rtol=1e-12, atol=1e-12
            )
            p.validate_observation_sequence(saved)
            with g.OnlineDatasetStream(run) as stream:
                online = next(stream)
                torch.testing.assert_close(saved.inputs, online.task.inputs, rtol=0, atol=0)
                torch.testing.assert_close(saved.targets, online.task.targets, rtol=0, atol=0)
                assert saved.recipe_json == online.task.recipe_json
                stream.acknowledge(online.task_id, used_for_training=False)
            assert g.run_generation(run, directory).attempted == 0
            row.update(
                status="PASS",
                root=h.tolist(),
                left=left.tolist(),
                right=right.tolist(),
                scalar_target=expected.tolist(),
                scalar_observed=transformed.tolist(),
                score_max_error=float(np.max(np.abs(saved.scores[:, 0].numpy() - expected))),
                observed_max_error=float(np.max(np.abs(saved.inputs[:, 0].numpy() - transformed))),
                saved_online="PASS",
                observation_replay="PASS",
                resume_attempts=0,
            )
        except (ValueError, RuntimeError, AssertionError, MemoryError) as error:
            row.update(status="FAIL", error=repr(error))
        (args.out / f"case-{case['id']:02}.json").write_text(json.dumps(row, indent=2) + "\n")
        summary.append({k: row[k] for k in ("id", "reducer", "status")})
    result = {
        "requested": len(cases),
        "passed": sum(r["status"] == "PASS" for r in summary),
        "failed": sum(r["status"] == "FAIL" for r in summary),
        "pending": 0,
        "cases": summary,
        "scope": (
            "finite graph/edge/reducer/observation assembly only; "
            "full L1/L2 catalogs and source-law equivalence not verified"
        ),
    }
    (args.out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))
    if result["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
