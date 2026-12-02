"""Finite actual Kumo cluster catalog tasks and independent frozen-kernel equations."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from dirichlet_catalog_walkthrough import request as base_request

from r0.modules import generation as g
from r0.modules import priors as p


def request():
    catalog = ",".join(p.KumoClusterSpec(norm, 0.2, 0.8, 2.0).token() for norm in (1, 2))
    raw = json.dumps(asdict(base_request())).replace("lin,quad", catalog)
    return g.request_from_dict(json.loads(raw))


def verify_function(raw):
    function = p.frozen_function_from_dict(raw)
    assert isinstance(function, p.FrozenEMFunction)
    x = np.arange(3 * function.input_width, dtype=np.float64).reshape(3, -1) / 3 - 1
    centers, scales = np.asarray(function.centers), np.asarray(function.scales)
    distance = np.sum(np.abs(x[:, None] - centers[None]) ** function.p, axis=2) ** (1 / function.p)
    logits = -0.5 * np.log(2 * np.pi * scales**2) - (distance / scales) ** function.q
    masses = np.exp(logits - logits.max(axis=1, keepdims=True))
    expected = (masses / masses.sum(axis=1, keepdims=True)) @ np.asarray(function.linear.matrix).T
    actual = p.evaluate_frozen_function(function, torch.tensor(x)).numpy()
    error = float(np.max(np.abs(actual - expected)))
    assert error < 1e-10
    return {
        "function": raw,
        "query": x.tolist(),
        "expected": expected.tolist(),
        "actual": actual.tolist(),
        "max_error": error,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    run = request()
    (args.out / "request.json").write_text(json.dumps(asdict(run), indent=2) + "\n")
    result = g.run_generation(run, args.out / "saved")
    assert result.completed == 4
    assert result.failed == 0
    saved = list(g.load_group(next((args.out / "saved").rglob("data-*.zip"))))
    norms = set()
    errors = []
    with g.OnlineDatasetStream(run) as stream:
        for task in saved:
            item = next(stream)
            assert torch.equal(task.inputs, item.task.inputs)
            assert torch.equal(task.targets, item.task.targets)
            assert task.recipe_json == item.task.recipe_json
            record = json.loads(task.recipe_json)["recipe"]
            witnesses = []
            for node in record["recipe"]["nodes"]:
                raw = node["equation"]["function"]
                if raw["version"] != "frozen-em-function-v1":
                    continue
                witness = verify_function(raw)
                norms.add(raw["p"])
                errors.append(witness["max_error"])
                witnesses.append(witness)
            assert witnesses
            (args.out / f"task-{item.task_id}.json").write_text(
                json.dumps({"task_id": item.task_id, "kernels": witnesses}, indent=2) + "\n"
            )
            stream.acknowledge(item.task_id, used_for_training=False)
    assert norms == {1, 2}
    resume = g.run_generation(run, args.out / "saved")
    assert resume.attempted == 0
    report = {
        "version": "kumo-cluster-witness-v1",
        "completed": result.completed,
        "failed": result.failed,
        "kernel_checks": len(errors),
        "norms": sorted(norms),
        "max_error": max(errors),
        "saved_online": "EXACT",
        "archive_decode": "PASS",
        "resume_new_attempts": resume.attempted,
        "trained_tasks": 0,
        "scope": (
            "Actual four fresh tables; independent fixed-query frozen EM equations. "
            "Source norm weights, spread law/ranges and q remain caller-declared; "
            "not full Kumo reproduction."
        ),
    }
    (args.out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
