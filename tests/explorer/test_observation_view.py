"""Real saved and online observation tasks expose honest bounded pipeline views."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.explorer.lib.observation_view import inspect_observation_view


@pytest.mark.parametrize(
    "name", ["ordered-observation-cpu", "observed-tree-ensemble-cpu", "simulator-mnar-cpu"]
)
def test_saved_and_online_observation_views_match(name: str, tmp_path: Path) -> None:
    request = replace(g.load_request(Path(f"configs/generation/{name}.json")), count=1)
    with g.OnlineDatasetStream(request, workers=1) as stream:
        item = next(stream)
        task = item.task
        assert task.observation_truth is not None
        rows = [int(task.context_indices[0]), int(task.query_indices[0])]
        view = inspect_observation_view(task, rows)
        assert view["rows"] == rows
        assert view["episode_id"] == task.episode_id
        assert view["row_roles"] == ["context", "query"]
        assert view["learner_visible"]["context_targets"] == [float(task.targets[rows[0]]), None]
        assert view["clean_source"]["inputs"] == [
            [float(v) for v in row] for row in task.observation_truth.raw_inputs[rows]
        ]
        assert view["mask"]["final_missing_cells"] == int(torch.isnan(task.inputs).sum())
        assert view["mask"]["total_cells"] == task.inputs.numel()
        for actual, wanted in zip(
            view["learner_visible"]["inputs"], task.inputs[rows], strict=True
        ):
            assert actual == [None if torch.isnan(value) else float(value) for value in wanted]
        json.dumps(view, allow_nan=False)
        archive = tmp_path / f"{name}.zip"
        g.save_group(archive, [(item.task_id, task)], max_bytes=32 * 1024**2)
        loaded = next(iter(g.load_group(archive)))
        assert inspect_observation_view(loaded, rows) == view
        stream.acknowledge(item.task_id, used_for_training=False)
        if name == "ordered-observation-cpu":
            intermediate = view["intermediate_tables"]
            assert intermediate["available"] is True
            tables = intermediate["tables"]
            assert [stage["kind"] for stage in tables] == ["measurements", "moments"]
            assert tables[-1]["inputs"] == view["learner_visible"]["inputs"]
        else:
            assert view["intermediate_tables"]["available"] is False
        if name == "simulator-mnar-cpu":
            assert view["privileged"]["driver"]["available"] is True
            assert view["mask"]["plans"][0]["value"]["mode"] == "mnar-latent"


def test_imputation_does_not_report_initial_draws_as_final_missingness() -> None:
    request = replace(g.load_request(Path("configs/generation/imputation-cpu.json")), count=1)
    with g.OnlineDatasetStream(request, workers=1) as stream:
        task = next(stream).task
        view = inspect_observation_view(task, [0, 1])
    assert view["mask"]["final_missing_cells"] == 0
    assert any(value > 0 for row in view["privileged"]["mask_probabilities"] for value in row)
    assert "imputation" in [stage["kind"] for stage in view["stages"]]
    assert view["intermediate_tables"]["available"] is False


def test_schema_category_maps_are_retained() -> None:
    request = replace(
        g.load_request(Path("configs/generation/category-censor-polynomial-cpu.json")), count=1
    )
    with g.OnlineDatasetStream(request, workers=1) as stream:
        task = next(stream).task
        view = inspect_observation_view(task, [0, 1])
    assert task.feature_schema
    for column, feature in zip(view["schema"], task.feature_schema, strict=True):
        assert column["kind"] == feature.kind
        assert column["categories"] == list(feature.vocabulary)
        assert column["category_count"] == len(feature.vocabulary)


def test_plain_task_has_no_invented_observation_truth_and_rejects_bad_windows() -> None:
    task = p.generate_task(p.LinearRecipe(rows=16, context_rows=8), seed=1, task_id=0)
    view = inspect_observation_view(task, [0, 1])
    assert view["clean_source"]["available"] is False
    assert view["intermediate_tables"]["available"] is False
    assert view["mask"]["available"] is False
    for rows in ([], [0, 0], [True], [-1], [16], list(range(17))):
        with pytest.raises(ValueError, match="original rows"):
            inspect_observation_view(task, rows)
    with pytest.raises(ValueError, match="valid column"):
        inspect_observation_view(task, [0], column_start=task.inputs.shape[1])


def test_ordered_mask_stage_exposes_null_without_destroying_clean_source() -> None:
    request = g.load_request(Path("configs/generation/ordered-observation-cpu.json"))
    assert isinstance(request.observation, g.OrderedObservationRequest)
    sequence = request.observation.sequence()
    masked = replace(
        sequence,
        stages=(
            *sequence.stages,
            p.MaskObservationStage(p.MissingnessPlan("mcar", (0,), probability=1.0)),
        ),
    )
    request = replace(
        request,
        count=1,
        observation=g.OrderedObservationRequest.from_sequence(
            masked, seed=request.observation.seed
        ),
    )
    with g.OnlineDatasetStream(request, workers=1) as stream:
        task = next(stream).task
        view = inspect_observation_view(task, [0, 1])
    assert view["mask"]["final_missing_cells"] == len(task.inputs)
    assert view["intermediate_tables"]["available"] is True
    assert view["intermediate_tables"]["tables"][-1]["kind"] == "mask"
    assert all(row[0] is None for row in view["learner_visible"]["inputs"])
    assert all(row[0] is None for row in view["intermediate_tables"]["tables"][-1]["inputs"])
    assert all(row[0] is not None for row in view["clean_source"]["inputs"])
    json.dumps(view, allow_nan=False)
