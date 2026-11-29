"""Shared XGBoost tables use native objectives and retain no-refit model custody."""

import importlib
from dataclasses import asdict, replace

import numpy as np
import pytest

from r0.modules import priors as p
from r0.modules.priors.lib import shared_fit_backend


@pytest.mark.parametrize(
    ("objective", "width"), [("reg:squarederror", 2), ("binary:logistic", 1), ("multi:softprob", 3)]
)
def test_shared_xgboost_native_objectives_and_no_refit_replay(
    objective: str, width: int, monkeypatch: pytest.MonkeyPatch
):
    source = p.FunctionalCausalRecipe(
        p.LinearRecipe(rows=32, context_rows=16, features=1, signal_features=1, active_features=1),
        (
            p.FunctionalCausalNode(
                (), p.FrozenLinearFunction(((1.0,),)), p.JointRootBase("ball", 1)
            ),
            p.FunctionalCausalNode(
                (0,), p.FrozenLinearFunction(tuple((1.0,) for _ in range(width)))
            ),
            p.FunctionalCausalNode(
                (0,), p.FrozenLinearFunction(tuple((2.0,) for _ in range(width)))
            ),
        ),
        ((0, 0),),
        ((2, 0),),
    )
    plan = p.PopulationXGBoostPlan(
        rows=16, input_width=1, output_width=width, objective=objective, depth=2, estimators=2
    )
    pool_plan = p.PopulationTreePlan(
        rows=16,
        output_width=plan.target_width,
        task="regression" if objective == "reg:squarederror" else "classification",
        classes=width if objective == "multi:softprob" else 2,
    )
    pool = p.SharedFitPopulation(
        pool_plan,
        tuple((float(i),) for i in range(16)),
        tuple(
            tuple(
                float(i * i + j) if pool_plan.task == "regression" else float(i % pool_plan.classes)
                for j in range(plan.target_width)
            )
            for i in range(16)
        ),
        (0,),
        p.shared_fit_parent_identity(source, 1),
        "authored synthetic fixture",
    )
    graph = p.fit_shared_population_graph(
        source, pool, ((1, plan), (2, plan)), resampling=p.SharedFitResampling(rows=16), seed=11
    )
    backend = importlib.import_module("xgboost")
    fit = graph.fits[0]
    model = backend.train(
        plan.backend_parameters(fit.backend_seeds[0]),
        backend.DMatrix(np.asarray(pool.inputs), label=np.asarray(pool.targets)),
        num_boost_round=2,
    )
    assert fit.model_json == bytes(model.save_raw(raw_format="json")).decode("ascii")
    assert graph.fits[0].inputs == graph.fits[1].inputs == pool.inputs
    assert graph.fits[0].targets == graph.fits[1].targets == pool.targets

    def forbidden(*args: object, **kwargs: object):
        raise AssertionError("replay attempted backend fitting")

    monkeypatch.setattr(shared_fit_backend, "fit_shared_backend", forbidden)
    monkeypatch.setattr(backend, "train", forbidden)
    assert p.recipe_from_dict(asdict(graph)) == graph
    task = p.generate_task(graph, seed=2, task_id=3)
    p.explain_generation(task, (0, 2))
    with pytest.raises(ValueError, match="model|export"):
        replace(graph, fits=(replace(fit, model_json="{}"), graph.fits[1]))
