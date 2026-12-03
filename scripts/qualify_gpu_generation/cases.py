"""Explicit supported bare-device routes, not a promise for every wrapper or backend."""

import json
from dataclasses import replace
from pathlib import Path

from r0.modules import generation as g
from r0.modules import priors as p


def cases(root: Path):
    controls = p.LinearRecipe(
        rows=32, context_rows=16, features=4, signal_features=4, active_features=2
    )
    yield "linear-regression", controls, "torch-numerics-with-cpu-random-draws"
    yield (
        "linear-binary",
        replace(controls, task_type="binary", classes=2),
        "torch-numerics-with-cpu-random-draws",
    )
    yield (
        "linear-multiclass",
        replace(controls, task_type="multiclass", classes=3),
        "torch-numerics-with-cpu-random-draws",
    )
    for name in ("polynomial", "smooth", "fourier"):
        recipe = replace(
            g.load_request(root / "configs/generation" / f"{name}-cpu.toml").recipe, task=controls
        )
        if name == "smooth":
            recipe = replace(recipe, terms=8)
        if name == "fourier":
            recipe = replace(recipe, terms=16, calibration_rows=256)
        yield name, recipe, "torch-numerics-with-cpu-construction"
    for name, config in (("composite", "composite-cpu.toml"), ("exact-gp", "exact-gp-cpu.toml")):
        recipe = g.load_request(root / "configs/generation" / config).recipe
        yield (
            name,
            recipe,
            (
                "cpu-gp-construction-cuda-output-transport"
                if name == "exact-gp"
                else "torch-numerics-with-cpu-construction"
            ),
        )
    task = replace(controls, features=2, signal_features=2, active_features=2)
    nodes = tuple(
        p.FunctionalCausalNode(
            (), p.FrozenLinearFunction(((1.0,),)), p.JointRootBase("gaussian", 1)
        )
        for _ in range(2)
    )
    target = p.FunctionalCausalNode((0, 1), p.FrozenLinearFunction(((1.5, -0.5),)))
    yield (
        "functional-affine",
        p.FunctionalCausalRecipe(task, (*nodes, target), ((0, 0), (1, 0)), ((2, 0),)),
        "torch-frozen-function-evaluation",
    )
    native_task = replace(task, task_type="binary", classes=2)
    native_nodes = tuple(p.NativeCausalNode(node) for node in nodes)
    native_target = p.NativeCausalNode(
        p.FunctionalCausalNode((0, 1), p.FrozenLinearFunction(((0.0, 0.0), (1.5, -0.5)))),
        p.VariableDomain("binary", ("no", "yes"), "softmax"),
    )
    yield (
        "native-softmax",
        p.NativeCausalRecipe(native_task, (*native_nodes, native_target), ((0, 0), (1, 0)), (2, 0)),
        "torch-frozen-function-and-emission",
    )
    request = replace(
        g.load_request(root / "configs/generation/xavier-network-cpu.json"), count=1, group_size=1
    )
    with g.OnlineDatasetStream(request, workers=1) as stream:
        item = next(stream)
        frozen = p.recipe_from_dict(json.loads(item.task.recipe_json)["recipe"])
        stream.acknowledge(item.task_id, used_for_training=False)
    yield "frozen-network", frozen, "cpu-frozen-construction-torch-forward"
