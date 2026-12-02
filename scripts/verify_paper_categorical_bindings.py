"""Predeclared finite P1/M2 composition witness with scalar boundary reconstruction."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from r0.modules import generation as g
from r0.modules import priors as p


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=False)
    requests = []
    for profile in ("p1", "m2"):
        base = p.LinearRecipe(
            rows=16, features=2, signal_features=2, active_features=2, context_rows=8
        )
        if profile == "p1":
            network = p.sample_network(
                p.NetworkSamplingRequest(
                    2,
                    (4, 1),
                    families=("dense",),
                    activations=(p.CausalActivation("tanh"),),
                    dropout=0.0,
                ),
                named_rng=np.random.default_rng(5300010),
                raw_rng=np.random.default_rng(5300011),
            )
            source = p.PaperClassBoundaryRecipe(
                p.NetworkRecipe(base, network), 4, True, "population"
            )
        else:
            source = p.MitraRecipe(
                plan=p.PopulationTreePlan(
                    family="dt",
                    task="classification",
                    input_width=2,
                    rows=32,
                    depth=2,
                    estimators=1,
                ),
                mixed=p.MixedFitPopulation(categorical_fraction=(0.0, 0.0)),
                rows=16,
                context_rows=8,
            )
        plan = p.PaperCategorizationPlan(
            profile, (0, 1), (3, 5), (1.0, 1.0), (1.0, 1.0), "population", True
        )
        observation = g.OrderedObservationRequest.from_sequence(
            p.ObservationSequence((p.PaperCategorizationObservationStage(plan),)), seed=5300001
        )
        requests.append(
            (
                profile,
                g.RunRequest(
                    source,
                    seed=5300000,
                    count=12,
                    group_size=4,
                    max_seconds=120,
                    max_bytes=32_000_000,
                    observation=observation,
                ),
            )
        )
    (out / "manifest.json").write_text(
        json.dumps({name: asdict(request) for name, request in requests}, indent=2)
    )
    summary = []
    for name, request in requests:
        archive = out / name
        result = g.run_generation(request, archive)
        records = []
        with g.OnlineDatasetStream(request) as stream:
            for path in sorted(archive.rglob("data-*.zip")):
                for task in g.load_group(path):
                    online = next(stream)
                    truth = task.observation_truth
                    assert truth is not None
                    receipt = json.loads(truth.record_json)["stages"][0]["fit"]
                    raw_inputs = truth.raw_inputs.tolist()
                    errors = []
                    for fit in receipt["columns"]:
                        c = fit["column"]
                        expected = [
                            fit["permutation"][sum(b < row[c] for b in fit["boundaries"])]
                            for row in raw_inputs
                        ]
                        errors.append(expected != task.inputs[:, c].tolist())
                    source = json.loads(task.mechanism_json)
                    if name == "p1":
                        fit = source["fit"]
                        expected = [
                            fit["permutation"][sum(b < y for b in fit["boundaries"])]
                            for y in source["continuous_targets"]
                        ]
                        errors.append(expected != task.targets.tolist())
                    p.validate_observation_sequence(task)
                    raw = json.loads(task.recipe_json)
                    record = {
                        "task_id": raw["task_id"],
                        "raw_inputs": raw_inputs,
                        "inputs": task.inputs.tolist(),
                        "targets": task.targets.tolist(),
                        "feature_fit": receipt,
                        "target_fit": source.get("fit"),
                        "continuous_targets": source.get("continuous_targets"),
                        "scalar_mismatches": sum(errors),
                        "online_equal": task.recipe_json == online.task.recipe_json
                        and torch.equal(task.inputs, online.task.inputs)
                        and torch.equal(task.targets, online.task.targets),
                    }
                    records.append(record)
                    (out / f"{name}-task-{raw['task_id']:02d}.json").write_text(
                        json.dumps(record, indent=2)
                    )
                    stream.acknowledge(online.task_id, used_for_training=False)
        resume = g.run_generation(request, archive)
        summary.append(
            {
                "profile": name,
                "requested": 12,
                "completed": result.completed,
                "failed": result.failed,
                "pending": 12 - result.completed - result.failed,
                "applied_categorization": sum(r["feature_fit"]["applied"] for r in records),
                "scalar_mismatches": sum(r["scalar_mismatches"] for r in records),
                "online_all_equal": all(r["online_equal"] for r in records),
                "resume_attempted": resume.attempted,
            }
        )
    (out / "summary.json").write_text(
        json.dumps(
            {
                "profiles": summary,
                "training": "NOT_RUN",
                "source_scope": (
                    "authored counts/fraction/cardinality/shuffling; not full P1/M2 reproduction"
                ),
            },
            indent=2,
        )
    )
    assert all(
        r["completed"] == 12
        and r["failed"] == 0
        and r["scalar_mismatches"] == 0
        and r["online_all_equal"]
        and r["resume_attempted"] == 0
        for r in summary
    )


if __name__ == "__main__":
    main()
