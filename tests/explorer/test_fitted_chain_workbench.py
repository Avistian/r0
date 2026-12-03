"""Frozen fitted chains use current episode references without losing fit custody."""

import json
from pathlib import Path

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.explorer import ExplorerSession


def test_fitted_chain_binds_query_and_retains_source_across_saved_steps(tmp_path: Path):
    session = ExplorerSession(tmp_path)
    controls = session.request("construction_examples", {})["examples"][
        "Population fit: support-only dt regression (r0)"
    ]
    controls["skeleton"]["task"].update(rows=16, context_rows=8)
    controls["fits"][0]["plan"]["rows"] = 8
    source = g.GraphConstruction(json.dumps(controls), 11).build(
        p.CausalLimits(), episode_seed=37, task_id=41
    )
    task = p.generate_task(source, seed=43, task_id=47)
    g.save_group(tmp_path / "query.zip", [(47, task)], max_bytes=8 * 1024**2)
    session.request("open", {"archive": "query.zip", "task_id": "47"})
    prepared = session.request("chain_controls", {})["chain_controls"]
    policy = json.loads(prepared["policy_json"])
    assert policy["bounds_lifecycle"] == "source-reference-population"
    assert (policy["reference_seed"], policy["reference_task_id"]) == ("43", "47")
    assert policy["reference_rows"] == 16
    assert session.task is not None
    assert session.task.recipe_json == task.recipe_json
    original = json.loads(task.recipe_json)["recipe"]
    assert (original["fit_seed"], original["fit_task_id"]) == (37, 41)
    for basis in ("origin", "current"):
        result = session.request(
            "chain_append",
            {"basis": basis, "policy_json": prepared["policy_json"], "max_seconds": 45},
        )
    record = json.loads(result["recipe_json"])
    assert record["recipe"]["origin"] == original
    assert [step["basis"] for step in record["recipe"]["steps"]] == ["origin", "current"]
    reopened = session.request("open", {"archive": result["archive"], "task_id": "47"})
    assert reopened["recipe_json"] == result["recipe_json"]
    trace = session.request("graph", {"indices": [9, 2, 9], "max_seconds": 45})["graph"]
    assert trace["rows"] == [9, 2, 9]
    assert {node["id"].split(":")[0] for node in trace["nodes"]} == {"origin", "parent", "current"}
    replay = session.request("chain_replay", {"max_seconds": 45})
    assert replay["recipe_json"] == result["recipe_json"]
    reset = session.request("chain_reset", {"max_seconds": 45})
    assert reset["recipe_json"] == task.recipe_json
