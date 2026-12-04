"""Support policies bind current query rows while retaining historical fit custody."""

import json
from pathlib import Path

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.explorer import ExplorerSession


def test_support_policy_saved_query_session(tmp_path: Path) -> None:
    session = ExplorerSession(tmp_path)
    controls = session.request("construction_examples", {})["examples"][
        "Population fit: support-only dt regression (r0)"
    ]
    controls["skeleton"]["task"].update(rows=16, context_rows=8)
    controls["fits"][0]["plan"]["rows"] = 8
    source = g.GraphConstruction(json.dumps(controls), 11).build(
        p.CausalLimits(),
        episode_seed=37,
        task_id=41,
    )
    task = p.generate_task(source, seed=43, task_id=47)
    g.save_group(tmp_path / "query.zip", [(47, task)], max_bytes=8 * 1024**2)
    opened = session.request("open", {"archive": "query.zip", "task_id": "47"})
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
            "expected_episode_id": opened["view"]["episode_id"],
        },
    )
    pair = result["intervention"]
    saved = g.load_causal_pair(tmp_path / pair["path"])
    record = json.loads(saved.after.recipe_json)["recipe"]
    assert record["request"]["base"] == json.loads(task.recipe_json)["recipe"]
    assert record["request"]["reference_seed"] == 43
    assert record["request"]["reference_task_id"] == 47
    assert record["request"]["base"]["fit_seed"] == 37
    assert record["request"]["base"]["fit_task_id"] == 41
    assert record["request"]["reference_rows"] == 16
    reopened = ExplorerSession(tmp_path).request("open_intervention", {"path": pair["path"]})
    assert reopened["intervention"] == pair
