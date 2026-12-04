"""Source diagnostics may retain query-selected tasks, but cannot train on them."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from r0.modules import generation as g
from r0.modules import priors as p


def quality_request() -> g.RunRequest:
    source = g.RunRequest(
        p.LinearRecipe(rows=32, context_rows=16, features=2, signal_features=2, active_features=2),
        seed=3,
        count=1,
        max_seconds=20,
        max_bytes=8 * 1024**2,
    )
    return g.source_quality_request(source, p.SourceQualityPolicy("op", signal_check=False))


@pytest.mark.parametrize("coverage", [False, True])
def test_legacy_query_selected_candidate_can_be_skipped_but_not_trained(coverage: bool) -> None:
    request = quality_request()
    plan = g.CoveragePlan((g.CoverageStratum("legacy", request),), total=1, require_fresh=False)
    stream = g.OnlineCoverageStream(plan) if coverage else g.OnlineDatasetStream(request)
    with stream:
        item = next(stream)
        assert item.accepted_by_source is True
        assert item.training_eligible is False
        before = stream.state_dict()
        with pytest.raises(ValueError, match="query.*selection"):
            stream.acknowledge(item.task_id, used_for_training=True)
        assert stream.state_dict() == before
        assert stream.current is item
        stream.acknowledge(item.task_id, used_for_training=False)
        with pytest.raises(StopIteration):
            next(stream)


@pytest.mark.parametrize("coverage", [False, True])
def test_context_quality_saved_online_replay_and_training_acknowledgement(
    tmp_path: Path, coverage: bool
) -> None:

    request = quality_request()
    assert request.construction is not None
    controls = json.loads(request.construction.controls_json)
    controls["policy"].update(
        version="source-quality-policy-context-v2",
        require_class_match=False,
    )
    request = replace(request, construction=g.GraphConstruction(json.dumps(controls), seed=42))
    result = g.run_generation(request, tmp_path)
    assert result.completed == 1
    assert result.failed == 0
    saved = next(g.load_group(next(tmp_path.rglob("*.zip"))))
    plan = g.CoveragePlan((g.CoverageStratum("context", request),), total=1, require_fresh=False)
    stream = g.OnlineCoverageStream(plan) if coverage else g.OnlineDatasetStream(request)
    with stream:
        item = next(stream)
        assert item.accepted_by_source is True
        assert item.training_eligible is True
        assert item.task.recipe_json == saved.recipe_json
        stream.acknowledge(item.task_id, used_for_training=True)
        with pytest.raises(StopIteration):
            next(stream)
    assert g.run_generation(request, tmp_path).attempted == 0
