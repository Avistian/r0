"""Saved population-XGBoost chains retain their whole fitting source."""

import json
from pathlib import Path

from r0.modules.explorer import ExplorerSession


def test_population_xgboost_chain_saved_workflow_retains_fitting_source(tmp_path: Path):
    session = ExplorerSession(tmp_path)
    controls = session.request("construction_examples", {})["examples"][
        "Population XGBoost: support-only · functional linear → row forest → linear"
    ]
    original = session.request(
        "construct", dict(controls=controls, construction_seed=17, seed=71, task_id=73)
    )
    prepared = session.request("chain_controls", {})["chain_controls"]
    policy = json.loads(prepared["policy_json"])
    assert policy["bounds_lifecycle"] == "source-reference-population"
    assert (policy["reference_seed"], policy["reference_task_id"]) == ("71", "73")
    assert policy["reference_rows"] == 16
    assert session.task is not None
    assert session.task.recipe_json == original["recipe_json"]
    for basis in ("origin", "current"):
        result = session.request(
            "chain_append",
            {"basis": basis, "policy_json": prepared["policy_json"], "max_seconds": 45},
        )
    record = json.loads(result["recipe_json"])["recipe"]
    assert record["version"] == "population-xgboost-intervention-chain-r0-v1"
    assert record["source"] == json.loads(original["recipe_json"])["recipe"]
    assert [step["basis"] for step in record["steps"]] == ["origin", "current"]
    opened = session.request("open", {"archive": result["archive"], "task_id": "73"})
    assert opened["recipe_json"] == result["recipe_json"]
    trace = session.request("graph", {"indices": [9, 2, 9], "max_seconds": 45})["graph"]
    assert trace["kind"] == "population_xgboost_intervention_chain"
    assert trace["rows"] == [9, 2, 9]
    assert trace["chain"]["steps"] == 2
    assert (
        session.request("chain_replay", {"max_seconds": 45})["recipe_json"] == result["recipe_json"]
    )
    assert (
        session.request("chain_reset", {"max_seconds": 45})["recipe_json"]
        == original["recipe_json"]
    )
