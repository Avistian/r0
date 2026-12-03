"""Public construction keeps whole fitted sources and declared query references."""

import json
from dataclasses import asdict

import numpy as np
import pytest

from r0.modules import generation as g
from r0.modules import priors as p


@pytest.mark.parametrize(
    ("population", "seed"), [("support-only", 37), ("independent-ancestors", 43)]
)
def test_construction_retains_whole_query_source_and_current_bounds(population: str, seed: int):
    base = p.FunctionalCausalRecipe(
        p.LinearRecipe(rows=16, context_rows=8, features=2, signal_features=2, active_features=2),
        (
            p.FunctionalCausalNode(
                (), p.FrozenLinearFunction(((1.0,),)), p.JointRootBase("gaussian", 1)
            ),
            p.FunctionalCausalNode((0,), p.FrozenLinearFunction(((1000.0,),))),
            p.FunctionalCausalNode((1,), p.FrozenLinearFunction(((3.0,),))),
        ),
        ((0, 0), (1, 0)),
        ((2, 0),),
    )
    prior = p.XGBoostParameterPrior(
        p.PopulationXGBoostPlan(
            rows=8 if population == "support-only" else 16, input_width=1, output_width=1
        ),
        version="population-xgboost-parameter-prior-v1",
    )
    source = p.sample_parameterized_xgboost_population_graph(
        base,
        ((1, prior),),
        population=population,
        seed=37,
        task_id=41,
        parameter_rng=np.random.default_rng(1),
        target_rng=np.random.default_rng(2),
        backend_rng=np.random.default_rng(3),
    )
    original = p.generate_task(source, seed=seed, task_id=41)
    record = json.loads(original.recipe_json)
    draft = {
        "profile": "explicit-typed-policy-r0-v1",
        "streams": ["3", "5", "7"],
        "kind": "hard",
        "mode": "matched",
        "bounds_lifecycle": "source-reference-population",
        "count": 1,
        "eligibility": [1],
        "locations": [{"node": 1, "channels": [0]}],
    }
    chains: list[p.PopulationXGBoostInterventionChain] = []
    for basis in ("origin", "current"):
        construction = g.GraphConstruction(
            json.dumps(
                {
                    "topology": "intervention-chain",
                    "parent_record": record,
                    "policy_json": json.dumps(draft),
                    "basis": basis,
                }
            ),
            11,
        )
        assert construction.task_record() == json.loads(json.dumps(asdict(source.task)))
        result = construction.build(p.CausalLimits(), episode_seed=seed, task_id=41)
        assert isinstance(result, p.PopulationXGBoostInterventionChain)
        assert asdict(result.source) == asdict(source)
        assert result.source.fit_seed == 37
        assert result.steps[-1].policy.request.reference_seed == seed
        assert result.steps[-1].policy.request.reference_task_id == 41
        record = json.loads(p.generate_task(result, seed=seed, task_id=41).recipe_json)
        chains.append(result)
    assert chains[0].steps[0].policy.bounds[0].minimum == (float(original.inputs[:, 1].min()),)
    assert len(chains[-1].steps) == 2
    assert (
        chains[-1].steps[-1].policy.bounds[0].minimum
        == chains[-1].steps[-1].policy.bounds[0].maximum
    )
    assert p.recipe_from_dict(record["recipe"]) == chains[-1]
