"""Literal query-shift equations, support invariance and guarded replay."""

import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import Literal

import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p


@pytest.mark.parametrize(
    ("coordinates", "expected"),
    [
        ("raw", [21.0, -3.0]),
        ("support-scaled-offset", [22.0, -2.0]),
        ("support-centered", [19.0, -5.0]),
    ],
)
def test_literal_query_equations_and_support_invariance(
    coordinates: str, expected: list[float]
) -> None:
    inputs = torch.tensor(
        [[1.0, 11.0], [10.0, 12.0], [5.0, 13.0], [-2.0, 14.0]], dtype=torch.float64
    )
    specs = (p.QueryShiftSpec(0, multiplier=2.0, offset=1.0, coordinates=coordinates),)
    support, query = torch.tensor([2, 0]), torch.tensor([3, 1])
    actual, receipt = p.apply_query_shifts(specs, inputs, support, query)
    torch.testing.assert_close(actual[support], inputs[support], rtol=0, atol=0)
    torch.testing.assert_close(actual[:, 1], inputs[:, 1], rtol=0, atol=0)
    assert [float(v) for v in actual[[1, 3], 0]] == expected
    assert [float(v) for v in inputs[:, 0]] == [1.0, 10.0, 5.0, -2.0]
    assert receipt["context_rows"] == [2, 0]
    assert receipt["query_rows"] == [3, 1]
    altered = inputs.clone()
    altered[query, 0] = torch.tensor([100.0, -100.0], dtype=torch.float64)
    _, second = p.apply_query_shifts(specs, altered, support, query)
    assert second["fits"] == receipt["fits"]
    assert second["binding"] != receipt["binding"]
    assert (
        p.query_shift_specs_from_dict(json.loads(json.dumps([asdict(s) for s in specs]))) == specs
    )


def test_constant_support_floor_collapse_and_reversal() -> None:
    inputs = torch.tensor([[5.0, 2.0], [9.0, 3.0], [5.0, 4.0]], dtype=torch.float64)
    specs = (
        p.QueryShiftSpec(
            0, multiplier=0.0, offset=2.0, coordinates="support-centered", scale_floor=0.5
        ),
        p.QueryShiftSpec(1, multiplier=-1.0, coordinates="raw"),
    )
    actual, receipt = p.apply_query_shifts(specs, inputs, torch.tensor([0, 2]), torch.tensor([1]))
    assert [float(v) for v in actual[1]] == [6.0, -3.0]
    assert receipt["fits"][0]["population_std"] == 0
    assert receipt["fits"][0]["effective_scale"] == 0.5
    torch.testing.assert_close(actual[[0, 2]], inputs[[0, 2]], rtol=0, atol=0)


@pytest.mark.parametrize(
    ("context", "query"), [([0, 0], [1, 2]), ([0], [0, 2]), ([0], [2]), ([0], [1, 3])]
)
def test_invalid_partition_rejected(context: list[int], query: list[int]) -> None:
    with pytest.raises(ValueError, match="partition"):
        p.apply_query_shifts(
            (p.QueryShiftSpec(0),),
            torch.ones((3, 1), dtype=torch.float64),
            torch.tensor(context),
            torch.tensor(query),
        )


def test_typed_bounds_nonfinite_and_inputs_unchanged_on_late_failure() -> None:
    inputs = torch.tensor([[1.0, 1.0], [1e308, 1e308], [2.0, 2.0]], dtype=torch.float64)
    before = inputs.clone()
    with pytest.raises(ValueError, match="nonfinite"):
        p.apply_query_shifts(
            (
                p.QueryShiftSpec(0, multiplier=0.0, coordinates="raw"),
                p.QueryShiftSpec(1, multiplier=2.0, coordinates="raw"),
            ),
            inputs,
            torch.tensor([0, 2]),
            torch.tensor([1]),
        )
    torch.testing.assert_close(inputs, before, rtol=0, atol=0)
    with pytest.raises(ValueError, match="continuous"):
        p.apply_query_shifts(
            (p.QueryShiftSpec(0),),
            inputs,
            torch.tensor([0, 2]),
            torch.tensor([1]),
            (p.TrainingFeature("count"), p.TrainingFeature()),
        )
    with pytest.raises(p.GenerationResourceError, match="limits"):
        p.apply_query_shifts(
            (p.QueryShiftSpec(0),),
            inputs,
            torch.tensor([0, 2]),
            torch.tensor([1]),
            limits=p.CausalLimits(working_bytes=1),
        )
    with pytest.raises(ValueError, match="specification"):
        p.QueryShiftSpec(0, multiplier=float("inf"))


@pytest.mark.parametrize(
    ("task_type", "classes"), [("regression", 0), ("binary", 2), ("multiclass", 3)]
)
def test_shift_composes_before_encoding_masking_and_archive_resume(
    tmp_path: Path, task_type: Literal["regression", "binary", "multiclass"], classes: int
) -> None:
    shifts = (
        p.QueryShiftSpec(0, multiplier=-1.0, offset=0.5, coordinates="support-centered"),
        p.QueryShiftSpec(2, multiplier=0.0, offset=1.0, coordinates="raw"),
    )
    observation = g.ObservationRequest(
        p.MissingnessPlan("mcar", (0,), probability=0.2),
        query_shifts=shifts,
        moments=(p.SupportMomentSpec(0),),
        encodings=(p.ColumnEncoding(2, "binary", cutpoints=(0.0,), vocabulary=("low", "high")),),
        imputations=(p.ImputationSpec(0, "mean"),),
        target_transform=p.SupportTargetTransformPlan() if not classes else None,
    )
    recipe = p.LinearRecipe(
        rows=16,
        context_rows=8,
        features=3,
        signal_features=3,
        active_features=2,
        task_type=task_type,
        classes=classes,
    )
    request = g.RunRequest(
        recipe,
        seed=31,
        count=1,
        group_size=1,
        max_seconds=60,
        max_bytes=8_000_000,
        observation=observation,
    )
    assert g.request_from_dict(json.loads(json.dumps(asdict(request)))) == request
    generated = g.run_guarded(request, tmp_path)
    assert generated.returncode == 0, generated.stderr
    task = next(g.load_group(next(tmp_path.rglob("data-*.zip"))))
    original = p.generate_task(recipe, seed=31, task_id=0)
    baseline = replace(observation, query_shifts=()).apply(original, p.CausalLimits())
    torch.testing.assert_close(
        task.inputs[task.context_indices], baseline.inputs[task.context_indices], rtol=0, atol=0
    )
    torch.testing.assert_close(task.targets, baseline.targets, rtol=0, atol=0)
    assert [float(v) for v in task.inputs[task.query_indices, 2]] == [1.0] * 8
    restored = p.restore_observation_source(task)
    torch.testing.assert_close(restored.inputs, original.inputs, rtol=0, atol=0)
    assert restored.feature_schema == original.feature_schema
    record = json.loads(task.recipe_json)
    assert record["observation"]["version"] == "r0-missing-observation-v9"
    assert observation.matches(record, p.CausalLimits())
    assert not replace(observation, query_shifts=()).matches(record, p.CausalLimits())
    changed = task.inputs.clone()
    changed[task.query_indices[0], 0] += 0.1
    with pytest.raises(ValueError, match="values or mask"):
        replace(task, inputs=changed)
    resumed = g.run_guarded(request, tmp_path)
    assert resumed.summary is not None
    assert resumed.summary["generated"] == 0


@pytest.mark.parametrize(("multiplier", "expected"), [(0.0, -1e308), (1.0, 1e308)])
def test_identity_and_collapse_do_not_overflow_unused_centering(
    multiplier: float, expected: float
) -> None:
    inputs = torch.tensor([[-1e308], [1e308], [-1e308]], dtype=torch.float64)
    result, _ = p.apply_query_shifts(
        (p.QueryShiftSpec(0, multiplier=multiplier, coordinates="support-centered"),),
        inputs,
        torch.tensor([0, 2]),
        torch.tensor([1]),
    )
    assert result[1, 0].item() == expected
    torch.testing.assert_close(result[[0, 2]], inputs[[0, 2]], rtol=0, atol=0)
