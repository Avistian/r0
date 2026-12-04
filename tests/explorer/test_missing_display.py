"""Missing observations retain their denominators and original cell identities."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from r0.modules.explorer import inspect_rows, inspect_task
from r0.modules.generation import OnlineDatasetStream, load_request
from r0.modules.priors import LinearRecipe, TrainingFeature, generate_task


def test_numeric_categorical_and_all_missing_columns_remain_json_safe() -> None:
    original = generate_task(
        LinearRecipe(rows=16, context_rows=8, features=3, signal_features=3, active_features=3),
        seed=27,
        task_id=0,
    )
    inputs = torch.stack(
        (
            torch.arange(16, dtype=torch.float64),
            torch.full((16,), float("nan"), dtype=torch.float64),
            torch.arange(16, dtype=torch.float64) % 4,
        ),
        dim=1,
    )
    inputs[:8, 0] = float("nan")
    inputs[0, 2] = float("nan")
    task = replace(
        original,
        inputs=inputs,
        missing_mask=torch.isnan(inputs),
        feature_schema=(
            TrainingFeature(),
            TrainingFeature("categorical", ("red", "blue")),
            TrainingFeature("count"),
        ),
    )
    before = task.inputs.clone()
    view = inspect_task(task, sample_rows=16)
    continuous, categorical, count = [feature["summary"] for feature in view["features"]]
    assert continuous["count"] == 8
    assert continuous["observed_count"] == 8
    assert continuous["missing_count"] == 8
    assert continuous["total_count"] == 16
    assert continuous["mean"] == 11.5
    assert sum(continuous["histogram"]["counts"]) == 8
    assert categorical == {
        "categories": ["red", "blue"],
        "counts": [0, 0],
        "count": 0,
        "observed_count": 0,
        "missing_count": 16,
        "total_count": 16,
    }
    assert count["count"] == 15
    assert count["missing_count"] == 1
    assert "categories" not in count
    rows = inspect_rows(task, [0, 15])
    assert rows[0]["inputs"] == [None, None, None]
    assert rows[0]["display_inputs"] == [None, None, None]
    assert rows[1]["inputs"] == [15.0, None, 3.0]
    assert rows[1]["display_inputs"] == [15.0, None, 3]
    assert view["split_counts"] == {"context": 8, "query": 8}
    json.dumps(view, allow_nan=False)
    torch.testing.assert_close(task.inputs, before, rtol=0, atol=0, equal_nan=True)


def test_all_missing_numeric_column_has_no_invented_distribution() -> None:
    original = generate_task(LinearRecipe(rows=16, context_rows=8), seed=27, task_id=0)
    inputs = original.inputs.clone()
    inputs[:, 0] = float("nan")
    task = replace(original, inputs=inputs, missing_mask=torch.isnan(inputs))
    summary = inspect_task(task)["features"][0]["summary"]
    assert summary["histogram"] == {"counts": [], "edges": []}
    assert summary["mean"] is None
    assert summary["min"] is None
    assert summary["missing_count"] == summary["total_count"] == 16
    json.dumps(inspect_task(task), allow_nan=False)


@pytest.mark.parametrize("field", ["inputs", "targets", "scores"])
def test_unmasked_nonfinite_values_are_not_reinterpreted_as_missing(field: str) -> None:
    task = generate_task(LinearRecipe(rows=16, context_rows=8), seed=27, task_id=0)
    getattr(task, field).view(-1)[0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        inspect_task(task)
    with pytest.raises(ValueError, match="finite"):
        inspect_rows(task, [0])


@pytest.mark.parametrize(
    "name", ["measured-tree-ensemble", "observed-tree-ensemble", "quantile-tree-ensemble"]
)
def test_generated_observation_presets_report_actual_missing_cells(name: str) -> None:
    request = load_request(Path(f"configs/generation/{name}-cpu.json"))
    with OnlineDatasetStream(request, workers=1) as stream:
        item = next(stream)
        task = item.task
        stream.acknowledge(item.task_id, used_for_training=False)
    assert task.missing_mask is not None
    view = inspect_task(task)
    assert sum(f["summary"]["missing_count"] for f in view["features"]) == int(
        task.missing_mask.sum()
    )
    for feature in view["features"]:
        summary = feature["summary"]
        assert summary["observed_count"] + summary["missing_count"] == len(task.inputs)
    json.dumps(view, allow_nan=False)
