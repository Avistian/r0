"""Legacy whole-table diagnostics and context-safe TabICL training stay distinct."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from r0.modules import generation as g


def request(*, context_only: bool) -> g.RunRequest:
    path = Path(__file__).parents[2] / "configs/generation/tabicl-retried-mlp-cpu.json"
    result = g.load_request(path)
    assert result.construction is not None
    controls = json.loads(result.construction.controls_json)
    controls["request"]["source"]["max_classes"] = 0
    controls["request"]["max_attempts"] = 2
    if context_only:
        controls["request"]["version"] = "tabicl-retry-request-context-v2"
    return replace(result, count=1, construction=g.GraphConstruction(json.dumps(controls), 0))


@pytest.mark.parametrize("coverage", [False, True])
@pytest.mark.parametrize("context_only", [False, True])
def test_tabicl_selection_eligibility_precedes_training_and_cursor_update(
    coverage: bool,
    context_only: bool,
) -> None:
    source = request(context_only=context_only)
    plan = g.CoveragePlan(
        (g.CoverageStratum("tabicl", replace(source, start=0)),), total=1, start=4
    )
    stream = g.OnlineCoverageStream(plan) if coverage else g.OnlineDatasetStream(source)
    with stream:
        item = next(stream)
        assert item.accepted_by_source is True
        assert item.training_eligible is context_only
        before = stream.state_dict()
        if not context_only:
            with pytest.raises(ValueError, match="query.*selection"):
                stream.acknowledge(item.task_id)
            assert stream.state_dict() == before
        stream.acknowledge(item.task_id, used_for_training=context_only)
        with pytest.raises(StopIteration):
            next(stream)


def test_context_example_saved_online_and_resume(tmp_path: Path) -> None:
    path = Path(__file__).parents[2] / "configs/generation/tabicl-context-mix-cpu.json"
    source = replace(g.load_request(path), count=1)
    result = g.run_generation(source, tmp_path)
    assert result.completed == 1
    assert result.failed == 0
    saved = next(g.load_group(next(tmp_path.rglob("*.zip"))))
    with g.OnlineDatasetStream(source) as stream:
        item = next(stream)
        assert item.task.recipe_json == saved.recipe_json
        assert item.training_eligible is item.accepted_by_source
        stream.acknowledge(item.task_id, used_for_training=item.training_eligible)
    assert g.run_generation(source, tmp_path).attempted == 0
