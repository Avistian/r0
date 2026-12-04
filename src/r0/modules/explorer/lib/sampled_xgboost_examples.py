"""Small actual-XGBoost examples and precise retained parameter provenance."""

from dataclasses import asdict
from typing import Any

from r0.modules import priors as p


def sampled_xgboost_examples() -> dict[str, Any]:
    task = p.LinearRecipe(
        rows=32, context_rows=24, features=2, signal_features=2, active_features=2
    )
    skeleton = p.FunctionalCausalRecipe(
        task,
        (
            p.FunctionalCausalNode(
                (), p.FrozenLinearFunction(((1.0, 0.0), (0.0, 1.0))), p.JointRootBase("gaussian", 2)
            ),
            p.FunctionalCausalNode((0,), p.FrozenLinearFunction(((1.0, -1.0),))),
        ),
        ((0, 0), (0, 1)),
        ((1, 0),),
    )
    plan = p.XGBoostFitPlan(input_width=2, output_width=1, rows=32, max_bin=16)
    return {
        "XGBoost sampled depth/count (pinned law)": {
            "topology": "sampled-xgboost-fitted",
            "skeleton": asdict(skeleton),
            "priors": [{"node": 1, "prior": asdict(p.XGBoostParameterPrior(plan))}],
        },
        "XGBoost sampled depth/count (r0 law)": {
            "topology": "sampled-xgboost-fitted",
            "skeleton": asdict(skeleton),
            "priors": [
                {
                    "node": 1,
                    "prior": asdict(
                        p.XGBoostParameterPrior(
                            plan,
                            depth_rate=1.0,
                            count_rate=1.0,
                            depth_cap=3,
                            count_cap=2,
                            profile="r0-capped-exponential-xgboost-v1",
                        )
                    ),
                }
            ],
        },
    }


def sampled_xgboost_details(recipe: dict[str, Any]) -> dict[str, Any] | None:
    if recipe.get("version") != "sampled-xgboost-functional-causal-v1":
        return None
    samples = dict(recipe["parameter_samples"])
    return {
        "kind": "sampled-independent-xgboost-shared-vector",
        "notice": (
            "Actual CPU histogram XGBoost fitted once on independent synthetic inputs/targets. "
            "Depth and estimator count are sampled before fitting; native fitted models and "
            "parameter/input/target/backend-seed receipts are archived. Next and replay keep "
            "the same fitted mechanisms. Construct again explicitly to draw and fit anew. "
            "This entry does not automatically nest mechanisms or select a population, support, "
            "ancestor or batch lifecycle. Backend internal random draws are not captured."
        ),
        "fits": [
            {
                "node": fit["node"],
                "actual_plan": fit["realization"]["plan"],
                "parameter_prior": samples[fit["node"]]["prior"],
                "parameter_source": samples[fit["node"]]["source"],
                "parameter_draws": samples[fit["node"]]["raw"],
                "parameter_initial_rng": samples[fit["node"]]["initial_rng"],
                "parameter_final_rng": samples[fit["node"]]["final_rng"],
                "backend_parameters": fit["realization"]["backend_parameters"],
                "fit_raw_draw_count": len(fit["realization"]["raw"]),
            }
            for fit in recipe["fits"]
        ],
    }
