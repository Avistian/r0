"""Existing explorer policy transport retains explicitly frozen population fits."""

import json
from pathlib import Path

from r0.modules import generation as g
from r0.modules.explorer import ExplorerSession


def test_frozen_batch_policy_saved_session(tmp_path: Path) -> None:
    session = ExplorerSession(tmp_path)
    controls = session.request("construction_examples", {})["examples"][
        "Population fit: batch-refit-reference dt regression (r0)"
    ]
    controls["skeleton"]["task"].update(rows=16, context_rows=8)
    controls["fits"][0]["plan"]["rows"] = 16
    original = session.request(
        "construct",
        {
            "controls": controls,
            "construction_seed": "11",
            "seed": "37",
            "task_id": "41",
        },
    )
    result = session.request(
        "sample_intervention_policy",
        {
            "policy_json": json.dumps(
                {
                    "profile": "explicit-typed-policy-r0-v1",
                    "streams": ["1", "2", "3"],
                    "kind": "hard",
                    "bounds_lifecycle": "source-reference-population",
                    "mode": "matched",
                    "count": 1,
                    "eligibility": [0],
                    "locations": [{"node": 0, "channels": [0]}],
                }
            ),
            "max_seconds": 45,
            "expected_episode_id": original["view"]["episode_id"],
        },
    )
    pair = result["intervention"]
    saved = g.load_causal_pair(tmp_path / pair["path"])
    raw = json.loads(saved.after.recipe_json)["recipe"]
    assert raw["request"]["base"] == json.loads(original["recipe_json"])["recipe"]
    assert raw["runtime"]["base"] == raw["request"]["base"]
    assert session.task is not None
    assert session.task.recipe_json == original["recipe_json"]
    reopened = ExplorerSession(tmp_path).request("open_intervention", {"path": pair["path"]})
    assert reopened["intervention"] == pair
