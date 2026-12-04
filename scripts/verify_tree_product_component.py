"""Literal tree-times-linear component, saved/online parity; not a sampled Kumo prior."""

import argparse
import hashlib
import json
import subprocess
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from r0.modules import generation as g
from r0.modules import priors as p


def main(out: Path, kumo: bool = False) -> None:
    out.mkdir(parents=True, exist_ok=False)
    tree = p.FrozenTreeFunction(2, ((0,),), ((0.25,),), (((-2.0,), (3.0,)),))
    product = (p.FrozenKumoProductFunction if kumo else p.FrozenProductFunction)(
        tree, p.FrozenLinearFunction(((0.0, 1.0),))
    )
    root = p.FunctionalCausalNode(
        (), p.FrozenLinearFunction(((1.0, 0.0), (0.0, 1.0))), p.JointRootBase("gaussian", 2)
    )
    recipe = p.FunctionalCausalRecipe(
        p.LinearRecipe(rows=32, context_rows=16, features=2, signal_features=2, active_features=2),
        (root, p.FunctionalCausalNode((0,), product)),
        ((0, 0), (0, 1)),
        ((1, 0),),
    )
    request = g.RunRequest(recipe, seed=7300000, count=2, max_seconds=60, max_bytes=8_000_000)
    manifest = {
        "source": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "requested_ids": [0, 1],
        "request": asdict(request),
        "construction": "authored fixed Kumo-product" if kumo else "authored fixed cheap-product",
        "source_prior_equivalence": "NOT_ESTABLISHED",
        "trained": 0,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    probes = torch.tensor([[0.24, 2.0], [0.25, -1.0], [0.26, 2.0]], dtype=torch.float64)
    actual = p.evaluate_frozen_function(product, probes)
    np.testing.assert_array_equal(actual.numpy(), [[-4.0], [2.0], [6.0]])
    run = g.run_generation(request, out / "run")
    assert run.completed == 2
    assert run.failed == 0
    saved = [
        task for path in sorted((out / "run").rglob("data-*.zip")) for task in g.load_group(path)
    ]
    reports = []
    with g.OnlineDatasetStream(request) as stream:
        for item, task in zip(stream, saved, strict=True):
            x = task.inputs.numpy()
            expected = np.where(x[:, 0] > 0.25, 3.0, -2.0) * x[:, 1]
            np.testing.assert_allclose(task.targets.numpy(), expected, rtol=0, atol=1e-14)
            assert item.task.recipe_json == task.recipe_json
            assert torch.equal(item.task.inputs, task.inputs)
            assert torch.equal(item.task.targets, task.targets)
            reports.append(
                {
                    "task_id": item.task_id,
                    "status": "VERIFIED",
                    "inputs": x.tolist(),
                    "targets": task.targets.tolist(),
                    "expected": expected.tolist(),
                    "saved_online_equal": True,
                }
            )
            stream.acknowledge(item.task_id, used_for_training=False)
    resume = g.run_generation(request, out / "run")
    assert resume.attempted == 0
    (out / "report.json").write_text(
        json.dumps(
            {
                "requested": 2,
                "verified": len(reports),
                "failed": 0,
                "pending": 0,
                "probes": probes.tolist(),
                "expected_probe_values": [-4, 2, 6],
                "observed_probe_values": actual[:, 0].tolist(),
                "resume_new_attempts": 0,
                "tasks": reports,
                "scope": "tree-child product operation; not source catalog law",
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--kumo", action="store_true")
    args = parser.parse_args()
    main(args.out, args.kumo)
