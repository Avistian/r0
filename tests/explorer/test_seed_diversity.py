"""Public campaign actions retain every seed and leave the active dataset alone."""

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.explorer import ExplorerSession


def test_seed_campaign_preserves_active_task_and_exact_requests(tmp_path: Path) -> None:
    source = p.generate_task(p.LinearRecipe(rows=16, context_rows=8), seed=1, task_id=2)
    g.save_group(tmp_path / "active.zip", [(2, source)], max_bytes=1024**2)
    session = ExplorerSession(tmp_path)
    before = session.request("open", {"archive": "active.zip", "task_id": 2})
    seeds = ["9007199254740993", "9007199254740995"]
    result = session.request(
        "seed_diversity",
        {
            "request_json": json.dumps({"recipe": asdict(p.LinearRecipe(rows=16, context_rows=8))}),
            "seeds": seeds,
            "task_id": "2",
        },
    )["seed_diversity"]
    assert [case["seed"] for case in result["cases"]] == seeds
    assert [case["status"] for case in result["cases"]] == ["complete", "complete"]
    assert all(case["diagnostic"]["status"] == "available" for case in result["cases"])
    assert all(case["structure"]["available"] is False for case in result["cases"])
    assert result["cases"][0]["episode_id"] != result["cases"][1]["episode_id"]
    assert session.request("view", {}) == before
    saved = json.loads((tmp_path / result["report_path"]).read_text())
    assert saved["cases"][0]["effective_request"]["seed"] == int(seeds[0])
    assert json.loads(result["report_json"]) == saved


def test_seed_campaign_retains_worker_failures_and_attempt_receipts(tmp_path: Path) -> None:
    session = ExplorerSession(tmp_path)
    result = session.request(
        "seed_diversity", {"request_json": json.dumps({"recipe": {"rows": 0}}), "seeds": ["1", "2"]}
    )["seed_diversity"]
    assert result["completed"] == 0
    assert result["failed"] == 2
    for case in result["cases"]:
        assert case["status"] == "failed"
        assert case["error"]
        assert case["attempt_records"]
        assert case["effective_request"]["recipe"]["rows"] == 0
        assert case["resources"]["returncode"] != 0
        assert all((tmp_path / path).is_file() for path in case["attempt_records"])
    assert session.task is None


def test_seed_campaign_keeps_valid_constant_graph_without_filter(tmp_path: Path) -> None:
    task = p.LinearRecipe(rows=16, context_rows=8, features=1, signal_features=1, active_features=1)
    graph = p.FunctionalCausalRecipe(
        task,
        (
            p.FunctionalCausalNode(
                (), p.FrozenLinearFunction(((0.0,),)), p.JointRootBase("gaussian", 1)
            ),
            p.FunctionalCausalNode((0,), p.FrozenLinearFunction(((2.0,),))),
        ),
        ((0, 0),),
        ((1, 0),),
    )
    result = ExplorerSession(tmp_path).request(
        "seed_diversity", {"request_json": json.dumps({"recipe": asdict(graph)}), "seeds": ["1"]}
    )["seed_diversity"]
    case = result["cases"][0]
    assert case["status"] == "complete"
    assert case["structure"]["graphs"][0]["nodes"] == 2
    assert case["structure"]["graphs"][0]["edges"] == 1
    assert case["realized"]["context_constant_or_empty_features"] == 1
    assert case["diagnostic"]["status"] == "available"
    assert case["diagnostic"]["losses"]["constant"] == [0.0] * 4


def test_seed_campaign_admission_preserves_session_without_starting_workers(tmp_path: Path) -> None:
    import pytest

    session = ExplorerSession(tmp_path)
    request = json.dumps({"recipe": asdict(p.LinearRecipe(rows=16, context_rows=8))})
    cases: tuple[dict[str, Any], ...] = (
        {"seeds": []},
        {"seeds": ["1", "1"]},
        {"seeds": [True]},
        {"seeds": ["1"] * 5},
        {"max_seconds": 11},
        {"max_bytes": 65 * 1024**2},
    )
    for overrides in cases:
        with pytest.raises(ValueError, match="[Ss]eed|seconds|MiB"):
            session.request("seed_diversity", {"request_json": request, **overrides})
    assert session.task is None
    assert list(tmp_path.iterdir()) == []
