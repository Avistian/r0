"""Saved task cohorts preserve task/attempt/row denominators without pooling features."""

import json
from dataclasses import asdict, replace
from pathlib import Path

import pytest

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.explorer import ExplorerSession


def cohort_fixture(root: Path, exhausted: bool):
    source = g.RunRequest(
        p.LinearRecipe(rows=16, context_rows=8, features=2, signal_features=2, active_features=2),
        seed=3,
        count=1,
        group_size=1,
        max_seconds=30,
        max_bytes=8 * 1024**2,
    )
    request = replace(
        g.source_quality_request(
            source,
            p.SourceQualityPolicy(
                "op",
                max_attempts=2,
                signal_check=False,
                minimum_active_features=3 if exhausted else 1,
                require_class_match=False,
                version="source-quality-policy-context-v2",
            ),
            retry_seed=42,
        ),
        count=2,
    )
    result = g.run_guarded(request, root / "cohort")
    assert result.returncode == 0, result.stderr
    entries: list[dict[str, str]] = []
    for path in sorted((root / "cohort").rglob("data-*.zip")):
        task = next(g.load_group(path))
        entries.append(
            {
                "archive": str(path.relative_to(root)),
                "task_id": str(json.loads(task.recipe_json)["task_id"]),
            }
        )
    return request, entries


@pytest.mark.parametrize("exhausted", [False, True])
def test_saved_cohort_retains_real_reports_and_denominators(tmp_path: Path, exhausted: bool):
    request, entries = cohort_fixture(tmp_path, exhausted)
    session = ExplorerSession(tmp_path)
    session.request("open", entries[0])
    active = session.task
    before = {str(path): path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}
    result = session.request(
        "rejection_view",
        {"request_json": json.dumps(asdict(request)), "cohort": entries, "column": 0},
    )
    view = result["rejection_cohort"]
    assert view["tasks"] == {
        "requested": 2,
        "inspected": 2,
        "unavailable": 0,
        "accepted": 0 if exhausted else 2,
        "exhausted": 2 if exhausted else 0,
    }
    assert view["attempts"]["total"] == (4 if exhausted else 2)
    assert view["attempts"]["rejected"] == (4 if exhausted else 0)
    assert view["rows"] == {
        "first_context": 16,
        "returned_context": 16,
        "basis": "sum across inspected tasks; no pooled value histogram",
    }
    for item in view["entries"]:
        task = next(g.load_group(tmp_path / item["archive"]))
        expected = g.explain_requested_task(request, task, [0], column_start=0)
        assert item["report"]["comparison"] == expected["comparison"]
    partial = session.request(
        "rejection_view",
        {
            "request_json": json.dumps(asdict(request)),
            "cohort": [*entries, {"archive": "missing.zip", "task_id": "0"}],
        },
    )["rejection_cohort"]
    assert partial["tasks"]["inspected"] == 2
    assert partial["tasks"]["unavailable"] == 1
    assert partial["entries"][-1]["status"] == "unavailable"
    wrong = replace(request, seed=request.seed + 1)
    empty = session.request(
        "rejection_view",
        {
            "request_json": json.dumps(asdict(wrong)),
            "cohort": entries,
        },
    )["rejection_cohort"]
    assert empty["tasks"]["inspected"] == 0
    assert empty["tasks"]["unavailable"] == 2
    assert empty["attempts"]["total"] == 0
    assert session.task is active
    assert {
        str(path): path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()
    } == before
    with pytest.raises(ValueError, match="inside"):
        session.request(
            "rejection_view",
            {
                "request_json": json.dumps(asdict(request)),
                "cohort": [{"archive": ".", "task_id": "0"}],
            },
        )
    with pytest.raises(ValueError, match="duplicate"):
        session.request(
            "rejection_view",
            {"request_json": json.dumps(asdict(request)), "cohort": [entries[0], entries[0]]},
        )
    with pytest.raises(ValueError, match="active dataset changed"):
        session.request("rejection_view", {"cohort": entries, "expected_episode_id": "stale"})
    assert {
        str(path): path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()
    } == before
