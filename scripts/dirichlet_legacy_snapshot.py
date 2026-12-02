"""Emit canonical legacy categorical records and RNG states for cross-checkout comparison."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from r0.modules import priors as p


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    records = []
    for mode in ("meta", "global", "local"):
        for policy in ("shared", "refresh"):
            rng = np.random.default_rng(42)
            sampler = p.CategoricalSampler(rng, default_mode=mode, policy=policy)
            for i in range(8):
                sampler.categorical(
                    p.CategoricalParameter(
                        "random_function_fct_type" if i % 2 else "cat_mode", ("a", "b", "c")
                    )
                )
            records.append({"record": asdict(sampler.freeze()), "rng": rng.bit_generator.state})
    functions = p.JointFunctionPrior(
        functions="lin,quad", matrix=p.JointMatrixPrior(families=("gaussian",))
    )
    request = p.JointGraphRequest(
        p.LinearRecipe(rows=16, context_rows=8, features=1, signal_features=1, active_features=1),
        ((), (0,), (1,)),
        (1, 1, 1),
        ((0, 0),),
        ((2, 0),),
        calibration_rows=4,
        function_prior=functions,
        root_prior=p.JointRootPrior(families=("gaussian",), function=functions),
    )
    graph = p.sample_joint_graph(
        request,
        **{
            name: np.random.default_rng(i)
            for i, name in enumerate(("named_rng", "raw_rng", "calibration_rng", "fit_rng"))
        },
    )
    task = p.generate_task(graph, seed=3, task_id=4)
    records.append(
        {
            "graph": asdict(graph),
            "recipe_json": task.recipe_json,
            "mechanism_json": task.mechanism_json,
            "inputs": task.inputs.tolist(),
            "targets": task.targets.tolist(),
        }
    )
    with args.out.open("x") as output:
        json.dump(records, output, sort_keys=True, separators=(",", ":"), allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
