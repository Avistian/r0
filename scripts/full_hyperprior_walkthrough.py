"""Finite whole-mechanism family packet; no retries, training or cloud execution."""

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


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=False)
    results: list[dict[str, Any]] = []
    controls = p.LinearRecipe(
        rows=24, context_rows=12, features=1, active_features=1, signal_features=1
    )
    for family in ("lin", "quad", "gp", "tree", "disc", "em", "mlp", "prod"):
        folder = out / family
        folder.mkdir()
        prior = p.JointFunctionPrior(
            functions=family,
            frequencies=8,
            max_discretization_cardinality=8,
            matrix=p.JointMatrixPrior(families=("gaussian",), simple_families=("gaussian",)),
        )
        context = p.JointSamplingContext(np.random.default_rng(59), mode="global")
        plan = p.sample_joint_function(
            context, "original", input_width=1, output_width=1, calibration_rows=16, prior=prior
        )
        original = p.materialize_joint_function(
            plan,
            context.freeze(),
            rng=np.random.default_rng(61),
            fit_rng=np.random.default_rng(67),
            calibration=np.random.default_rng(71).normal(size=(16, 1)),
            calibration_id="original-fixture",
        )
        nodes = (
            p.FunctionalCausalNode((), original.function, p.JointRootBase("gaussian", 1)),
            p.FunctionalCausalNode((0,), original.function),
            p.FunctionalCausalNode((1,), p.FrozenLinearFunction(((3.0,),))),
        )
        base = p.FunctionalCausalRecipe(controls, nodes, ((0, 0),), ((2, 0),))
        construction = g.GraphConstruction(
            json.dumps(
                {
                    "topology": "full-hyperprior-intervention",
                    "base": asdict(base),
                    "priors": [asdict(prior), asdict(prior)],
                    "calibration_rows": 16,
                },
                sort_keys=True,
            ),
            73,
        )
        request = g.RunRequest(
            controls,
            seed=79,
            count=2,
            max_seconds=120,
            max_bytes=64_000_000,
            construction=construction,
        )
        result = g.run_generation(request, folder / "saved")
        record: dict[str, Any] = {"family": family, "run": asdict(result), "tasks": []}
        if result.failed or result.pending:
            record["status"] = "INCOMPLETE_NO_RETRY"
            results.append(record)
            continue
        saved = [
            task
            for path in sorted((folder / "saved").rglob("*.zip"))
            for task in g.load_group(path)
        ]
        with g.OnlineDatasetStream(request) as stream:
            for item, task in zip(stream, saved, strict=True):
                assert item.task.recipe_json == task.recipe_json
                assert item.task.mechanism_json == task.mechanism_json
                assert torch.equal(item.task.inputs, task.inputs)
                assert torch.equal(item.task.targets, task.targets)
                raw = json.loads(task.recipe_json)
                recipe = p.recipe_from_dict(raw["recipe"])
                assert isinstance(recipe, p.FullHyperpriorInterventionRecipe)
                replay = p.generate_task(recipe, seed=79, task_id=item.task_id)
                assert torch.equal(replay.targets, task.targets)
                assert torch.equal(replay.inputs, task.inputs)
                assert recipe.runtime.base == base
                p.explain_generation(task, [0, 23, 0])
                error = None
                if family == "lin":
                    # Observe root X directly. Unchanged label equation is Y=3*M(X),
                    # regardless of whether the root or middle mechanism was replaced.
                    middle = next(
                        (
                            r.function
                            for n, r in zip(recipe.selected, recipe.realizations, strict=True)
                            if n == 1
                        ),
                        base.nodes[1].function,
                    )
                    assert isinstance(middle, p.FrozenLinearFunction)
                    expected = 3.0 * middle.matrix[0][0] * task.inputs[:, 0]
                    error = float(torch.max(torch.abs(task.targets - expected)))
                    assert error < 1e-10
                record["tasks"].append(
                    {
                        "task_id": item.task_id,
                        "selected": recipe.selected,
                        "replacement_parameters": [r.plan.parameters for r in recipe.realizations],
                        "source_task_id": task.source_task_id,
                        "scalar_linear_error": error,
                        "saved_online_replay": "PASS",
                        "parents_roots_exogenous_preserved": True,
                    }
                )
                stream.acknowledge(item.task_id, used_for_training=False)
            assert stream.state_dict()["trained"] == 0
        assert g.run_generation(request, folder / "saved").attempted == 0
        record["status"] = "PASS"
        results.append(record)
    report = {
        "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "cases": results,
        "training_updates": 0,
        "rerolls": 0,
        "scope": (
            "TA selection and family retention; explicit r0 full priors and Gaussian calibration"
        ),
        "status": "PASS" if all(r["status"] == "PASS" for r in results) else "INCOMPLETE",
    }
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                "status": report["status"],
                "families": len(results),
                "report": str(out / "report.json"),
            }
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    main(parser.parse_args().out)
