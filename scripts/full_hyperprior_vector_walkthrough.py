"""Finite vector/pipeline/multi-label intervention witnesses, with literal descendants."""

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from r0.modules import generation as g
from r0.modules import priors as p

VERSION = "full-hyperprior-intervention-r0-v2"


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=False)
    results: list[dict[str, Any]] = []
    for family in ("lin", "quad", "gp", "tree", "disc", "em", "mlp", "prod"):
        prior = p.JointFunctionPrior(
            functions=family,
            frequencies=8,
            max_discretization_cardinality=8,
            matrix=p.JointMatrixPrior(families=("gaussian",), simple_families=("gaussian",)),
        )
        context = p.JointSamplingContext(np.random.default_rng(59), mode="global")
        plan = p.sample_joint_function(
            context,
            "original",
            input_width=2,
            output_width=2,
            calibration_rows=16,
            prior=prior,
        )
        original = p.materialize_joint_function(
            plan,
            context.freeze(),
            rng=np.random.default_rng(61),
            fit_rng=np.random.default_rng(67),
            calibration=np.random.default_rng(71).normal(size=(16, 2)),
            calibration_id="original-vector",
        )
        task = p.LinearRecipe(
            rows=24,
            context_rows=12,
            features=2,
            active_features=2,
            signal_features=2,
            task_type="multiclass",
            classes=3,
        )
        pipeline = p.CausalNodePipeline(
            2, stages=(p.CausalActivation("tanh"),), node_importance=3.0
        )
        nodes = (
            p.FunctionalCausalNode(
                (), original.function, p.JointRootBase("gaussian", 2), pipeline=pipeline
            ),
            p.FunctionalCausalNode((0,), p.FrozenLinearFunction(((1.0, 0.0),))),
            p.FunctionalCausalNode((0,), p.FrozenLinearFunction(((0.0, 1.0),))),
            p.FunctionalCausalNode((0,), p.FrozenLinearFunction(((-1.0, -1.0),))),
        )
        base = p.FunctionalCausalRecipe(task, nodes, ((0, 0), (0, 1)), ((1, 0), (2, 0), (3, 0)))
        controls = {
            "topology": "full-hyperprior-intervention",
            "base": asdict(base),
            "priors": [asdict(prior)],
            "calibration_rows": 16,
            "version": VERSION,
        }
        request = g.RunRequest(
            task,
            seed=79,
            count=2,
            max_seconds=120,
            max_bytes=64_000_000,
            construction=g.GraphConstruction(json.dumps(controls, sort_keys=True), 73),
        )
        folder = out / family
        result = g.run_generation(request, folder)
        row: dict[str, Any] = {
            "family": family,
            "run": asdict(result),
            "tasks": [],
            "status": "INCOMPLETE_NO_RETRY",
        }
        results.append(row)
        if result.failed or result.pending:
            continue
        saved = [t for path in sorted(folder.rglob("*.zip")) for t in g.load_group(path)]
        with g.OnlineDatasetStream(request) as stream:
            for item, stored in zip(stream, saved, strict=True):
                assert item.task.recipe_json == stored.recipe_json
                assert torch.equal(item.task.inputs, stored.inputs)
                assert torch.equal(item.task.targets, stored.targets)
                x, y = stored.inputs.T
                error = float(
                    torch.max(torch.abs(stored.scores - torch.stack((x, y, -x - y), dim=1)))
                )
                assert error < 1e-10
                raw = json.loads(stored.recipe_json)
                recipe = p.recipe_from_dict(raw["recipe"])
                assert isinstance(recipe, p.FullHyperpriorInterventionRecipe)
                assert recipe.selected == (0,)
                assert recipe.runtime.effective_runtime().nodes[1:] == nodes[1:]
                assert recipe.runtime.effective_runtime().nodes[0].pipeline == pipeline
                replay = p.generate_task(recipe, seed=79, task_id=item.task_id)
                assert torch.equal(replay.targets, stored.targets)
                p.explain_generation(stored, [0, 23, 0])
                row["tasks"].append(
                    {
                        "task_id": item.task_id,
                        "source_task_id": stored.source_task_id,
                        "literal_score_max_error": error,
                        "selected": list(recipe.selected),
                    }
                )
                stream.acknowledge(item.task_id, used_for_training=False)
            assert stream.state_dict()["trained"] == 0
        assert g.run_generation(request, folder).attempted == 0
        row["status"] = "PASS"
    report = {
        "version": "full-hyperprior-vector-witness-v1",
        "cases": results,
        "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "training_updates": 0,
        "rerolls": 0,
        "scope": (
            "Eight finite same-family vector redraw profiles with retained tanh pipelines "
            "and three protected label nodes; caller-declared r0 laws, "
            "not full source-prior equivalence."
        ),
        "status": "PASS" if all(row["status"] == "PASS" for row in results) else "INCOMPLETE",
    }
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                "status": report["status"],
                "families": len(results),
                "tasks": sum(len(r["tasks"]) for r in results),
            }
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args().out)
