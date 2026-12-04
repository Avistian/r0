"""Saved explorer policies retain the actual row-owned source."""

import json
from dataclasses import asdict
from pathlib import Path

import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.explorer import ExplorerSession


def population(family: str = "functional"):
    task = p.LinearRecipe(rows=16, context_rows=8, features=1, signal_features=1, active_features=1)
    base = p.FunctionalCausalRecipe(
        task,
        (
            p.FunctionalCausalNode(
                (), p.FrozenLinearFunction(((1.0,),)), p.JointRootBase("gaussian", 1)
            ),
            p.FunctionalCausalNode((0,), p.FrozenLinearFunction(((1000.0,),))),
            p.FunctionalCausalNode((1,), p.FrozenLinearFunction(((3.0,),))),
        ),
        ((1, 0),),
        ((2, 0),),
    )
    if family == "native":
        base = p.NativeCausalRecipe(
            task, tuple(p.NativeCausalNode(n) for n in base.nodes), ((1, 0),), (2, 0)
        )
    elif family == "vector":
        base = p.NativeVectorRecipe(
            task,
            tuple(p.NativeVectorNode(n, (p.VariableDomain(),)) for n in base.nodes),
            ((1, 0),),
            (2, 0),
        )
    elif family == "converted":
        base = p.ConvertedCausalRecipe(
            task,
            tuple(p.ConvertedCausalNode(n) for n in base.nodes),
            (p.ConvertedReadout(1, channel=0),),
            p.ConvertedReadout(2, channel=0),
        )
    plan = p.RecursiveForestPlan(
        input_width=1,
        intervals=((-1.0, 1.0),),
        leaf_mean=(5.0,),
        leaf_scale=(0.1,),
        source="r0-extension-v1",
        estimators=1,
        min_depth=0,
        max_depth=0,
        lifecycle="fresh-forest-per-row",
        populations=16,
    )
    return p.realize_recursive_population_graph(
        p.RecursivePopulationGraphRequest(base, (p.RecursiveNodePopulationPlan(1, plan),)),
        seed=37,
        task_id=41,
    )


@pytest.mark.parametrize("lifecycle", ["plain", "query"])
def test_population_policy_saved_session(tmp_path: Path, lifecycle: str) -> None:
    source = population()
    if lifecycle == "query":
        source = p.realize_calibrated_population_query(
            p.calibrate_population_graph(
                source, calibration_rows=32, calibration_seed=71, calibration_task_id=73
            ),
            seed=79,
            task_id=83,
        )
    original = source if isinstance(source, p.RecursivePopulationGraph) else source.original
    before = p.generate_task(source, seed=original.seed, task_id=original.task_id)
    session = ExplorerSession(tmp_path)
    g.save_group(tmp_path / "original.zip", [(original.task_id, before)], max_bytes=8 * 1024**2)
    session.request("open", {"archive": "original.zip", "task_id": original.task_id})
    draft = {
        "profile": "explicit-typed-policy-r0-v1",
        "streams": ["1", "2", "3"],
        "kind": "hard",
        "bounds_lifecycle": "source-reference-population",
        "mode": "matched",
        "count": 1,
        "eligibility": [1],
        "locations": [{"node": 1, "channels": [0]}],
    }
    initial_files = sorted(path.name for path in tmp_path.iterdir())
    with pytest.raises(ValueError, match="changed"):
        session.request(
            "sample_intervention_policy",
            {"policy_json": json.dumps(draft), "expected_episode_id": "stale"},
        )
    assert sorted(path.name for path in tmp_path.iterdir()) == initial_files
    result = session.request(
        "sample_intervention_policy",
        {
            "policy_json": json.dumps(draft),
            "max_seconds": 45,
            "expected_episode_id": before.episode_id,
        },
    )
    pair = result["intervention"]
    saved = g.load_causal_pair(tmp_path / pair["path"])
    recipe = p.recipe_from_dict(json.loads(saved.after.recipe_json)["recipe"])
    assert isinstance(recipe, p.SampledPopulationPolicy)
    assert asdict(recipe.source) == asdict(source)
    assert torch.equal(saved.before.inputs, before.inputs)
    assert session.task is not None
    assert session.task.episode_id == before.episode_id
    assert recipe.bounds[0].minimum == (float(before.inputs.min()),)
    trace = session.request(
        "intervention_graph",
        {"indices": [15, 0], "expected_intervention_id": pair["after_id"], "max_seconds": 45},
    )
    assert trace["after"]["kind"] == "sampled_row_population_policy"
    assert trace["after"]["rows"] == [15, 0]
    reopened = ExplorerSession(tmp_path).request("open_intervention", {"path": pair["path"]})
    assert reopened["intervention"] == pair
    session.request("open", {"archive": f"{pair['path']}/after.zip", "task_id": original.task_id})
    files = sorted(path.relative_to(tmp_path) for path in tmp_path.rglob("*"))
    with pytest.raises(ValueError, match="changed"):
        session.request("population_dag_replay", {"expected_episode_id": "stale"})
    assert sorted(path.relative_to(tmp_path) for path in tmp_path.rglob("*")) == files
    replay = session.request("population_dag_replay", {"max_seconds": 45})
    assert replay["view"]["episode_id"] == pair["after_id"]
    with pytest.raises(ValueError, match="nested"):
        session.request("sample_intervention_policy", {"policy_json": json.dumps(draft)})
