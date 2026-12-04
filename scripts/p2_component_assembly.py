"""Finite named P2-component profiles with explicit authored joint settings."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from r0.modules import generation as g
from r0.modules import priors as p


def matrix(values):
    return tuple(tuple(float(v) for v in row) for row in values)


def profile(kind, root_mode):
    classes = 0 if kind == "regression" else 2 if kind == "binary" else 3
    width = max(2, classes)
    topology = p.sample_causal_graph(
        p.CausalGraphPrior(family="redirection", nodes=4, redirection_probability=0.3),
        seed=7,
        task_id=0,
    )
    order = np.random.default_rng(8).permutation(4)
    observed = tuple((int(i), 0) for i in order[:2])
    target = (int(order[-1]), 0)
    identity = p.FrozenLinearFunction(matrix(np.eye(width)))
    selected = None
    if root_mode == "prototype":
        bank = p.sample_prototype_root(
            p.PrototypeRootPlan(
                p.JointRootBase("gaussian", width),
                reference_rows=32,
                rho=0.125,
                weights=p.PrototypeWeightLaw(trials=8, beta=1.0),
            ),
            rng=np.random.default_rng(9),
        )
        root = p.PrototypeRootBase(bank)
    else:
        probability = {"normal": 1.0, "uniform": 0.0, "mixed": 0.5}[root_mode]
        selected = p.sample_source_root_profile(
            p.SourceRootProfile(
                width, selector="p2-node-mixture-r0", p2_normal_probability=probability
            ),
            model_rng=np.random.default_rng(10),
            selection_rng=np.random.default_rng(11),
        )
        root = p.SourceRootBase(selected.law)
    rng = np.random.default_rng(12)
    network = p.sample_network(
        p.NetworkSamplingRequest(
            width,
            (width, width),
            families=("dense",),
            activations=(p.CausalActivation("tanh"),),
            weight_laws=("xavier-normal",),
            fan_in=False,
            dropout=0.0,
            bias_scale=0.1,
        ),
        named_rng=np.random.default_rng(13),
        raw_rng=np.random.default_rng(14),
    )
    tree = p.FrozenTreeFunction(
        width,
        ((int(rng.integers(width)),),),
        ((float(rng.normal()),),),
        (matrix(rng.normal(size=(2, width))),),
    )
    discretization = p.FrozenDiscretizationFunction(matrix(rng.normal(size=(3, width))), identity)
    functions = (identity, network.function, tree, discretization)
    nodes = []
    for i, parents in enumerate(topology.parents):
        domain = p.VariableDomain()
        if i == target[0] and classes:
            domain = p.VariableDomain(
                "binary" if classes == 2 else "categorical",
                tuple(f"class-{j}" for j in range(classes)),
                "softmax",
            )
        equation = p.FunctionalCausalNode(
            parents,
            functions[i],
            root if not parents else None,
            noise_scale=(0.0 if not parents else 0.1,) * width,
            version="functional-causal-node-v2",
        )
        nodes.append(p.NativeCausalNode(equation, domain))
    recipe = p.NativeCausalRecipe(
        p.LinearRecipe(
            rows=32,
            context_rows=16,
            features=2,
            signal_features=2,
            active_features=2,
            task_type=kind,
            classes=classes,
        ),
        tuple(nodes),
        observed,
        target,
    )
    request = {
        "recipe": asdict(recipe),
        "seed": 19,
        "count": 1,
        "group_size": 1,
        "max_seconds": 180,
        "max_bytes": 32000000,
    }
    scope = {
        "root_mode": root_mode,
        "parents": topology.parents,
        "observed": observed,
        "target": target,
        "functions": [type(f).__name__ for f in functions],
        "selected_root_law": None if selected is None else asdict(selected.law),
        "root_lifetime": "independent frozen bank"
        if root_mode == "prototype"
        else "frozen per-root law",
        "per_edge_noise_std": 0.1,
    }
    return request, scope


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    rows = []
    for kind in ("regression", "binary", "multiclass"):
        for mode in ("normal", "uniform", "mixed", "prototype"):
            name = f"{kind}-{mode}"
            raw, scope = profile(kind, mode)
            (args.out / f"{name}.json").write_text(json.dumps(raw, indent=2) + "\n")
            request = g.request_from_dict(raw)
            root = args.out / name
            result = g.run_generation(request, root)
            assert result.completed == 1
            assert result.failed == 0
            task = next(g.load_group(next(root.rglob("data-*.zip"))))
            with g.OnlineDatasetStream(request) as stream:
                item = next(stream)
                torch.testing.assert_close(task.inputs, item.task.inputs, rtol=0, atol=0)
                torch.testing.assert_close(task.targets, item.task.targets, rtol=0, atol=0)
                assert task.recipe_json == item.task.recipe_json
                stream.acknowledge(item.task_id, used_for_training=False)
            restored = p.recipe_from_dict(json.loads(task.recipe_json)["recipe"])
            replay = p.generate_task(restored, seed=19, task_id=0)
            torch.testing.assert_close(task.inputs, replay.inputs, rtol=0, atol=0)
            torch.testing.assert_close(task.targets, replay.targets, rtol=0, atol=0)
            probability_error = None
            if kind != "regression":
                scores = task.scores.numpy()
                weights = np.exp(scores - scores.max(axis=1, keepdims=True))
                expected = weights / weights.sum(axis=1, keepdims=True)
                np.testing.assert_allclose(
                    task.probabilities.numpy(), expected, rtol=1e-13, atol=1e-14
                )
                probability_error = float(np.max(np.abs(task.probabilities.numpy() - expected)))
            assert g.run_generation(request, root).attempted == 0
            rows.append(
                {
                    **scope,
                    "task_type": kind,
                    "probability_max_error": probability_error,
                    "saved_online": "PASS",
                    "frozen_replay": "PASS",
                    "resume": "PASS",
                }
            )
    report = {
        "profile": "p2-component-assembly-r0-v1",
        "cases": rows,
        "training": "NOT_RUN",
        "source_equivalence": "NOT_VERIFIED",
        "weights_and_hyperpriors": "AUTHORED_EXPLICIT_CONTROLS",
    }
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print("12 P2 component assembly tasks passed archive, online, replay and resume")


if __name__ == "__main__":
    main()
