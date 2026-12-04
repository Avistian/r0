"""Small identity-bound GP column and four graph-runtime lifecycle witnesses."""

import json

import numpy as np
from oracle import normalized

from r0.modules import priors as p


def column_cases(seed: int):
    population = p.realize_gp_columns(
        p.GPColumnRequest(rows=16, calibration_rows=32), seed=seed, task_id=59
    )
    task = p.LinearRecipe(rows=16, context_rows=8, features=2, signal_features=2, active_features=2)
    base = p.GPColumnRecipe(population, task)
    yield (
        "columns",
        base,
        seed,
        59,
        normalized(population.target, population.draw.values, population.calibration_inputs)[:, 0],
        [population.draw],
    )
    linear = p.GPColumnTarget("linear", ((0.7,), (-0.2,)), (0.1,))
    quadratic = p.GPColumnTarget(
        "quadratic", ((0.4,), (0.2,)), (0.0,), quadratic=(((0.1, 0.3), (-0.2, 0.4)),)
    )
    neural = p.GPColumnTarget(
        "neural",
        ((0.2,), (0.7,)),
        (0.3,),
        hidden=((0.4, -0.3), (0.2, 0.8)),
        hidden_bias=(0.2, -0.4),
    )
    for mode in ("matched", "fresh"):
        pair = p.generate_gp_column_pair(
            base, linear, mode=mode, fresh_seed=seed + 100 if mode == "fresh" else None
        )
        recipe = p.recipe_from_dict(json.loads(pair.after.recipe_json)["recipe"])
        assert isinstance(recipe, p.GPColumnTargetRecipe)
        rows = recipe.comparison.draw.values
        calibration = recipe.comparison.original.calibration_inputs
        yield (
            f"target-{mode}",
            recipe,
            seed,
            59,
            normalized(linear, rows, calibration)[:, 0],
            [recipe.comparison.draw],
        )
        for name, target in (("quadratic", quadratic), ("neural", neural)):
            linked = p.generate_gp_link_pair(recipe, target)
            recipe = p.recipe_from_dict(json.loads(linked.after.recipe_json)["recipe"])
            assert isinstance(recipe, p.GPColumnTargetLink)
            yield (
                f"link-{mode}-{name}",
                recipe,
                seed,
                59,
                normalized(target, rows, calibration)[:, 0],
                [],
            )


def root(seed: int, family: str) -> p.GPRootDAGRecipe:
    population = p.realize_gp_columns(
        p.GPColumnRequest(rows=16, calibration_rows=32), seed=seed, task_id=59
    )
    task = p.LinearRecipe(rows=16, context_rows=8, features=2, signal_features=2, active_features=2)
    root_node = p.FunctionalCausalNode(
        (), p.FrozenLinearFunction(((1.0, 0.0), (0.0, 1.0))), p.JointRootBase("gaussian", 2)
    )
    child = p.FunctionalCausalNode((0,), p.FrozenLinearFunction(((2.0, -1.0),)))
    if family == "functional":
        base = p.FunctionalCausalRecipe(task, (root_node, child), ((0, 0), (0, 1)), ((1, 0),))
    elif family == "native":
        base = p.NativeCausalRecipe(
            task,
            (p.NativeCausalNode(root_node), p.NativeCausalNode(child)),
            ((0, 0), (0, 1)),
            (1, 0),
        )
    elif family == "vector":
        base = p.NativeVectorRecipe(
            task,
            (
                p.NativeVectorNode(root_node, (p.VariableDomain(), p.VariableDomain())),
                p.NativeVectorNode(child, (p.VariableDomain(),)),
            ),
            ((0, 0), (0, 1)),
            (1, 0),
        )
    else:
        base = p.ConvertedCausalRecipe(
            task,
            (p.ConvertedCausalNode(root_node), p.ConvertedCausalNode(child)),
            (p.ConvertedReadout(0, channel=0), p.ConvertedReadout(0, channel=1)),
            p.ConvertedReadout(1, channel=0),
        )
    return p.GPRootDAGRecipe(population, base, (p.GPRootBinding(0, (0, 1)),))


def root_cases(seed: int, family: str):
    original = root(seed, family)
    calibrated = p.calibrate_gp_root_dag(
        original, calibration_rows=32, calibration_seed=seed + 14, calibration_task_id=67
    )
    query = p.realize_gp_root_calibration_query(calibrated, seed=seed + 24, task_id=73)
    fit = np.asarray(calibrated.fit.source.draw.values)
    fit_values = 2 * fit[:, 0] - fit[:, 1]
    center, scale = float(fit_values.mean()), float(fit_values.std())
    np.testing.assert_allclose(calibrated.calibration.center, (center,), atol=1e-12, rtol=0)
    np.testing.assert_allclose(calibrated.calibration.scale, (scale,), atol=1e-12, rtol=0)
    for name, recipe in (("raw", original), ("calibrated", calibrated), ("query", query)):
        current = recipe if isinstance(recipe, p.GPRootDAGRecipe) else recipe.original
        rows = np.asarray(current.source.draw.values)
        expected = 2 * rows[:, 0] - rows[:, 1]
        if name != "raw":
            expected = (expected - center) / scale
        yield (
            f"root-{family}-{name}",
            recipe,
            current.source.seed,
            current.source.task_id,
            expected,
            [current.source.draw],
        )
        for mode in ("matched", "population"):
            change = p.CausalInterventionRecipe(
                current.base,
                (p.SoftIntervention(1, function=p.FrozenLinearFunction(((-1.0, 4.0),))),),
                mode=mode,
                population=11,
            )
            after = p.intervene_gp_root_dag(recipe, change)
            rows = np.asarray(after.population.draw.values)
            expected = -rows[:, 0] + 4 * rows[:, 1]
            if name != "raw":
                expected = (expected - center) / scale
            yield (
                f"root-{family}-{name}-{mode}",
                after,
                current.source.seed,
                current.source.task_id,
                expected,
                [after.population.draw],
            )


def cases():
    for seed in (47, 53):
        yield from column_cases(seed)
        for family in ("functional", "native", "vector", "converted"):
            yield from root_cases(seed, family)
