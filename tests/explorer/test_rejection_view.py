"""Request-bound rejection diagnostics distinguish return, acceptance and selection scope."""

import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.explorer import ExplorerSession


def quality_request(*, context: bool, exhausted: bool = False) -> g.RunRequest:
    source = g.RunRequest(
        p.LinearRecipe(rows=64, context_rows=32, features=2, signal_features=2, active_features=2),
        seed=3,
        count=1,
        max_seconds=30,
        max_bytes=8 * 1024**2,
    )
    policy = p.SourceQualityPolicy(
        "op",
        max_attempts=2,
        signal_check=not exhausted,
        minimum_active_features=3 if exhausted else 1,
        require_class_match=not context,
        version="source-quality-policy-context-v2" if context else "source-quality-policy-r0-v1",
    )
    return g.source_quality_request(source, policy, retry_seed=42)


@pytest.mark.parametrize("context", [False, True])
def test_retained_filter_scope_request_and_full_task_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, context: bool
) -> None:
    session = ExplorerSession(tmp_path)
    req = quality_request(context=context)
    created = session.request(
        "generate_training", {"request_json": json.dumps(asdict(req)), "seed": 3, "task_id": 0}
    )
    assert session.task is not None
    original = session.task
    document = created["training_request_json"]
    from r0.modules.priors.lib import tabicl_filter_backend

    def no_refit(*args: object, **kwargs: object):
        raise AssertionError("diagnostic replay must not fit a filter")

    monkeypatch.setattr(tabicl_filter_backend, "fit_filter_forest", no_refit)
    report = session.request("rejection_view", {"request_json": document})["rejection_view"]
    assert report["status"] == "available"
    assert report["selection_scope"] == (
        "context-only" if context else "legacy all-row/query-dependent selection"
    )
    assert report["attempts"][0]["filter_statistics"] is not None
    assert report["comparison"]["first_attempt"]["target"]["count"] == 32
    assert report["comparison"]["returned"]["target"]["count"] == 32
    assert sum(report["comparison"]["returned"]["target"]["histogram"]["counts"]) == 32
    first_raw = json.loads(original.recipe_json)["quality_retry"]["attempts"][0]["source"]
    first_task = p.generate_task(
        p.recipe_from_dict(first_raw["recipe"]),
        seed=first_raw["seed"],
        task_id=first_raw["task_id"],
    )
    for key, candidate in (("first_attempt", first_task), ("returned", original)):
        histogram = report["comparison"][key]["target"]["histogram"]
        values = candidate.targets[candidate.context_indices].numpy()
        assert histogram["counts"] == np.histogram(values, bins=histogram["edges"])[0].tolist()
    assert session.task is original
    wrong = json.loads(document)
    wrong["seed"] += 1
    with pytest.raises(ValueError, match="binding differs"):
        session.request("rejection_view", {"request_json": json.dumps(wrong)})
    session.task = replace(original, targets=original.targets + 1)
    with pytest.raises(ValueError, match="differs from replay"):
        session.request("rejection_view", {"request_json": document})
    damaged = json.loads(original.recipe_json)
    damaged["quality_retry"]["attempts"][0]["filter"]["statistics"]["forest_mse"] += 0.1
    session.task = replace(original, recipe_json=json.dumps(damaged))
    with pytest.raises(ValueError, match="replay|differ"):
        session.request("rejection_view", {"request_json": document})
    session.task = original
    with pytest.raises(ValueError, match="active dataset changed"):
        session.request(
            "rejection_view", {"request_json": document, "expected_episode_id": "stale"}
        )
    session.request("open", {"archive": created["archive"], "task_id": 0})
    with pytest.raises(ValueError, match="request JSON"):
        session.request("rejection_view", {})
    assert session.request("rejection_view", {"request_json": document})["rejection_view"] == report


def test_exhausted_return_is_not_acceptance_and_unassessed_filter_not_invented(tmp_path: Path):
    session = ExplorerSession(tmp_path)
    req = quality_request(context=True, exhausted=True)
    created = session.request(
        "generate_training", {"request_json": json.dumps(asdict(req)), "seed": 3, "task_id": 0}
    )
    report = session.request("rejection_view", {"request_json": created["training_request_json"]})[
        "rejection_view"
    ]
    assert report["exhausted"]
    assert not report["accepted"]
    assert len(report["attempts"]) == 2
    assert all(
        a["reason"] == "few-active-features" and a["filter_statistics"] is None
        for a in report["attempts"]
    )
    assert report["comparison"]["returned_disposition"] == "exhausted final candidate; not accepted"
    assert (
        report["comparison"]["first_attempt"]["episode_id"]
        != report["comparison"]["returned"]["episode_id"]
    )
    session.request(
        "generate", {"recipe": {"rows": 16, "context_rows": 8}, "seed": 2, "task_id": 0}
    )
    assert session.request("rejection_view", {})["rejection_view"]["status"] == "unavailable"


def test_accepted_column_projection_does_not_invent_removed_feature_values(tmp_path: Path):
    graph = p.FunctionalCausalRecipe(
        p.LinearRecipe(rows=16, context_rows=8, features=2, signal_features=2, active_features=2),
        (
            p.FunctionalCausalNode(
                (), p.FrozenLinearFunction(((0.0,),)), p.JointRootBase("gaussian", 1)
            ),
            p.FunctionalCausalNode(
                (), p.FrozenLinearFunction(((1.0,),)), p.JointRootBase("gaussian", 1)
            ),
            p.FunctionalCausalNode((1,), p.FrozenLinearFunction(((2.0,),))),
        ),
        ((0, 0), (1, 0)),
        ((2, 0),),
    )
    source = g.RunRequest(graph, seed=3, count=1, max_seconds=30, max_bytes=8 * 1024**2)
    request = g.source_quality_request(
        source,
        p.SourceQualityPolicy(
            "op",
            signal_check=False,
            require_class_match=False,
            version="source-quality-policy-context-v2",
        ),
    )
    session = ExplorerSession(tmp_path)
    made = session.request(
        "generate_training", {"request_json": json.dumps(asdict(request)), "seed": 3, "task_id": 0}
    )
    report = session.request("rejection_view", {"request_json": made["training_request_json"]})[
        "rejection_view"
    ]
    assert report["accepted"]
    assert report["attempts"][0]["retained_columns"] == [1]
    assert report["comparison"]["first_attempt"]["feature"]["min"] == 0.0
    assert report["comparison"]["returned_column"] is None
    assert report["comparison"]["returned"]["feature"] is None
