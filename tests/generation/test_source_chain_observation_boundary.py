"""Whole GP and row sources must not silently lose outer observation receipts."""

import json
from pathlib import Path

import pytest

from r0.modules import generation as g
from r0.modules import priors as p


def source(topology: str):
    base = p.FunctionalCausalRecipe(
        p.LinearRecipe(rows=16, context_rows=8, features=2, signal_features=2, active_features=2),
        (
            p.FunctionalCausalNode(
                (),
                p.FrozenLinearFunction(((1.0, 0.0), (0.0, 1.0))),
                p.JointRootBase("gaussian", 2),
            ),
            p.FunctionalCausalNode((0,), p.FrozenLinearFunction(((2.0, -1.0),))),
            p.FunctionalCausalNode((1,), p.FrozenLinearFunction(((3.0,),))),
        ),
        ((0, 0), (1, 0)),
        ((2, 0),),
    )
    if topology == "gp-intervention-chain":
        population = p.realize_gp_columns(p.GPColumnRequest(rows=16), seed=47, task_id=59)
        return p.GPRootDAGRecipe(population, base, (p.GPRootBinding(0, (0, 1)),)), 47, 59
    plan = p.RecursiveForestPlan(
        input_width=2,
        intervals=((-1.0, 1.0), (-1.0, 1.0)),
        leaf_mean=(5.0,),
        leaf_scale=(0.1,),
        source="r0-extension-v1",
        estimators=1,
        min_depth=0,
        max_depth=0,
        lifecycle="fresh-forest-per-row",
        populations=16,
    )
    return (
        p.realize_recursive_population_graph(
            p.RecursivePopulationGraphRequest(base, (p.RecursiveNodePopulationPlan(1, plan),)),
            seed=37,
            task_id=41,
        ),
        37,
        41,
    )


@pytest.mark.parametrize("topology", ["gp-intervention-chain", "row-population-chain"])
@pytest.mark.parametrize("ordered", [False, True])
def test_source_chain_refuses_observation_envelope_before_construction(
    tmp_path: Path, topology: str, ordered: bool
):
    recipe, seed, task_id = source(topology)
    mask = p.MissingnessPlan("mcar", (0,), probability=1.0)
    observation = (
        g.OrderedObservationRequest.from_sequence(
            p.ObservationSequence((p.MaskObservationStage(mask),)), seed=19
        )
        if ordered
        else g.ObservationRequest(mask)
    )
    run = g.run_generation(
        g.RunRequest(
            recipe,
            seed=seed,
            start=task_id,
            count=1,
            group_size=1,
            observation=observation,
            max_seconds=30,
            max_bytes=8_000_000,
        ),
        tmp_path,
    )
    assert run.completed == 1, run
    task = next(iter(g.load_group(next(tmp_path.rglob("data-*.zip")))))
    assert task.observation_truth is not None
    assert task.missing_mask is not None
    assert task.missing_mask[:, 0].all()
    record = json.loads(task.recipe_json)
    assert record["recipe"]["version"] == recipe.version
    assert set(record) != {"recipe", "seed", "task_id", "execution"}
    draft = {
        "profile": "explicit-typed-policy-r0-v1",
        "streams": ["3", "5", "7"],
        "kind": "hard",
        "mode": "matched",
        "bounds_lifecycle": "source-reference-population",
        "count": 1,
        "eligibility": [0],
        "locations": [{"node": 0, "channels": [0]}],
    }
    controls = {
        "topology": topology,
        "parent_record": record,
        "policy_json": json.dumps(draft),
        "basis": "current",
    }
    before = {
        str(path): (path.read_bytes(), path.stat().st_mtime_ns)
        for path in tmp_path.rglob("*")
        if path.is_file()
    }
    with pytest.raises(ValueError, match="observed|wrapped|observation"):
        g.GraphConstruction(json.dumps(controls), 11).build(
            p.CausalLimits(), episode_seed=seed, task_id=task_id
        )
    assert {
        str(path): (path.read_bytes(), path.stat().st_mtime_ns)
        for path in tmp_path.rglob("*")
        if path.is_file()
    } == before
    plain = p.generate_task(recipe, seed=seed, task_id=task_id)
    controls["parent_record"] = json.loads(plain.recipe_json)
    chain = g.GraphConstruction(json.dumps(controls), 11).build(
        p.CausalLimits(), episode_seed=seed, task_id=task_id
    )
    assert isinstance(chain, (p.GPInterventionChain, p.PopulationInterventionChain))
    assert len(chain.steps) == 1
    assert p.generate_task(chain, seed=seed, task_id=task_id).observation_truth is None
