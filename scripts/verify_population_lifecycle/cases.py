"""Authored small population identities and four graph runtimes, preserving lifecycle laws."""

import numpy as np
from oracle import forest_values, graph_values

from r0.modules import priors as p

LIMITS = p.CausalLimits(parameters=8_000_000, working_bytes=2 * 1024**3)


def plain(seed: int, classes: int):
    task = p.LinearRecipe(rows=16, context_rows=8, features=2, signal_features=2, active_features=2)
    root = p.FunctionalCausalNode(
        (), p.FrozenLinearFunction(((1.0, 0.0), (0.0, 1.0))), p.JointRootBase("gaussian", 2)
    )
    child = p.FunctionalCausalNode((0,), p.FrozenLinearFunction(((1.0, 2.0),)))
    ancestors = p.FunctionalCausalRecipe(task, (root, child), ((0, 0), (0, 1)), ((1, 0),))
    plan = p.RecursiveForestPlan(
        input_width=2,
        estimators=2,
        min_depth=1,
        max_depth=1,
        task="classification" if classes else "regression",
        classes=classes,
        leaf_mean=() if classes else (0.0,),
        leaf_scale=() if classes else (1.0,),
        class_assignment="random-start-cycle" if classes else "none",
        tie_break="first-tree" if classes else "none",
        lifecycle="fresh-forest-per-row",
        populations=16,
    )
    request = p.RecursivePopulationRequest(
        ancestors, ((1, 0), (0, 1)), plan, tuple(f"category-{i}" for i in range(classes))
    )
    base = p.realize_recursive_population(request, seed=seed, task_id=59)
    yield f"plain-{classes}", base, seed, 59, forest_values(base.sample, base.parent_rows), None
    change = p.CausalInterventionRecipe(
        ancestors, (p.HardIntervention(0, channels=(0,), values=(7.0,)),)
    )
    for mode in ("matched", "population"):
        after = p.intervene_recursive_population(base, ancestors=change, mode=mode)
        yield (
            f"plain-{classes}-{mode}",
            after,
            seed,
            59,
            forest_values(after.sample, after.parent_rows),
            7.0,
        )


def graph(seed: int, family: str):
    task = p.LinearRecipe(rows=16, context_rows=8, features=1, signal_features=1, active_features=1)
    nodes = (
        p.FunctionalCausalNode(
            (), p.FrozenLinearFunction(((1.0,),)), p.JointRootBase("gaussian", 1)
        ),
        p.FunctionalCausalNode((0,), p.FrozenLinearFunction(((1.0,),))),
        p.FunctionalCausalNode((1,), p.FrozenLinearFunction(((3.0,),))),
    )
    if family == "functional":
        base = p.FunctionalCausalRecipe(task, nodes, ((0, 0),), ((2, 0),), limits=LIMITS)
    elif family == "native":
        base = p.NativeCausalRecipe(
            task, tuple(p.NativeCausalNode(n) for n in nodes), ((0, 0),), (2, 0), limits=LIMITS
        )
    elif family == "vector":
        base = p.NativeVectorRecipe(
            task,
            tuple(p.NativeVectorNode(n, (p.VariableDomain(),)) for n in nodes),
            ((0, 0),),
            (2, 0),
            limits=LIMITS,
        )
    else:
        base = p.ConvertedCausalRecipe(
            task,
            tuple(p.ConvertedCausalNode(n) for n in nodes),
            (p.ConvertedReadout(0, channel=0),),
            p.ConvertedReadout(2, channel=0),
            limits=LIMITS,
        )
    plan = p.RecursiveForestPlan(
        input_width=1,
        intervals=((-3.0, 3.0),),
        estimators=2,
        min_depth=1,
        max_depth=1,
        leaf_mean=(0.1,),
        leaf_scale=(1.0,),
        source="r0-extension-v1",
        lifecycle="fresh-forest-per-row",
        populations=16,
    )
    original = p.realize_recursive_population_graph(
        p.RecursivePopulationGraphRequest(
            base, (p.RecursiveNodePopulationPlan(1, plan),), limits=LIMITS
        ),
        seed=seed,
        task_id=59,
    )
    calibrated = p.calibrate_population_graph(
        original, calibration_rows=32, calibration_seed=seed + 14, calibration_task_id=67
    )
    query = p.realize_calibrated_population_query(calibrated, seed=seed + 24, task_id=73)
    fit = graph_values(calibrated.calibration_population)
    center, scale = float(fit.mean()), float(fit.std())
    np.testing.assert_allclose(calibrated.calibration.center, (center,), atol=1e-12, rtol=0)
    np.testing.assert_allclose(calibrated.calibration.scale, (scale,), atol=1e-12, rtol=0)
    for name, recipe in (("raw", original), ("calibrated", calibrated), ("query", query)):
        current = recipe if isinstance(recipe, p.RecursivePopulationGraph) else recipe.original
        expected = graph_values(current)
        if name != "raw":
            expected = (expected - center) / scale
        yield f"graph-{family}-{name}", recipe, current.seed, current.task_id, expected, None
        change = p.CausalInterventionRecipe(
            current.request.base,
            (p.SoftIntervention(2, function=p.FrozenLinearFunction(((6.0,),))),),
        )
        for mode in ("matched", "population"):
            from dataclasses import replace

            changed = replace(change, mode=mode, population=11)
            if name == "raw":
                after = p.intervene_recursive_population_graph(current, changed)
                raw = after
            else:
                after = p.intervene_calibrated_population(recipe, changed)
                raw = after.original
            expected = graph_values(raw, 6.0)
            if name != "raw":
                expected = (expected - center) / scale
            yield (
                f"graph-{family}-{name}-{mode}",
                after,
                current.seed,
                current.task_id,
                expected,
                None,
            )


def cases():
    for seed in (47, 53):
        for classes in (0, 2, 3):
            yield from plain(seed, classes)
        for family in ("functional", "native", "vector", "converted"):
            yield from graph(seed, family)
