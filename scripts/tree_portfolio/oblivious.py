"""Finite source-law oblivious fits with independent scalar bit-route accounting."""

import time
from dataclasses import asdict
from typing import Any

import numpy as np

from r0.modules import priors as p


def construct(case: dict[str, Any]) -> tuple[Any, dict[str, Any], float]:
    outputs = 3 if case["task"] == "multiclass" else 1
    context = p.JointSamplingContext(np.random.default_rng(case["seed"]), mode="local")
    plan = p.sample_joint_function(
        context,
        "tree",
        input_width=2,
        output_width=outputs,
        calibration_rows=32,
        prior=p.JointFunctionPrior(functions="tree"),
    )
    calibration = np.random.default_rng(7200100).normal(size=(32, 2))
    if case["schema"] == "constant-nuisance":
        calibration[:, 1] = 7.0
    start = time.perf_counter()
    realization = p.materialize_joint_function(
        plan,
        context.freeze(),
        rng=np.random.default_rng(case["seed"] + 100),
        fit_rng=np.random.default_rng(case["seed"] + 200),
        calibration=calibration,
        calibration_id="independent-oblivious-calibration",
    )
    fit = time.perf_counter() - start
    task = p.LinearRecipe(
        rows=64,
        context_rows=48,
        features=2,
        signal_features=2,
        active_features=2,
        task_type=case["task"],
        classes={"regression": 0, "binary": 2, "multiclass": 3}[case["task"]],
    )
    root = p.FunctionalCausalNode(
        (), p.FrozenLinearFunction(((1.0, 0.0), (0.0, 1.0))), p.JointRootBase("gaussian", 2)
    )
    recipe = p.FunctionalCausalRecipe(
        task,
        (root, p.FunctionalCausalNode((0,), realization.function)),
        ((0, 0), (0, 1)),
        tuple((1, i) for i in range(outputs)),
    )
    return (
        recipe,
        {
            "plan": asdict(plan),
            "decisions": asdict(context.freeze()),
            "realization": asdict(realization),
        },
        fit,
    )


def inspect_oblivious(
    record: dict[str, Any], rows: np.ndarray
) -> tuple[np.ndarray, dict[str, Any]]:
    function = record["nodes"][1]["function"]
    features, thresholds, leaves = function["features"], function["thresholds"], function["leaves"]
    outputs, paths, counts = [], [], []
    for selected, cuts, table in zip(features, thresholds, leaves, strict=True):
        indices = [
            sum(
                2**level
                for level, (feature, cut) in enumerate(zip(selected, cuts, strict=True))
                if row[feature] > cut
            )
            for row in rows
        ]
        outputs.append(np.array([table[index] for index in indices]))
        paths.append(indices)
        counts.append(np.bincount(indices, minlength=len(table)))
    flattened = np.concatenate(counts)
    probabilities = flattened[flattened > 0] / flattened.sum()
    return np.mean(outputs, axis=0), {
        "occupancy_semantics": (
            "per-tree strict-greater bit-index row counts; final scores are arithmetic mean"
        ),
        "leaf_counts": [c.tolist() for c in counts],
        "empty_leaves": int(sum(flattened == 0)),
        "leaf_entropy_bits": float(-sum(probabilities * np.log2(probabilities))),
        "realized_depth": len(features[0]),
        "paths_or_masses": paths,
        "leaf_count": sum(map(len, leaves)),
        "tree_count": len(features),
        "split_feature_counts": np.bincount(np.array(features).reshape(-1), minlength=2).tolist(),
    }
