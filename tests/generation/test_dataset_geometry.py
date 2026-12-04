"""Global hyperlaw selection preserves raw proposals and binds one task request."""

import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import Literal

import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p


def parameter(family: str, values: tuple[float, ...], conversion: str) -> g.GeometryParameter:
    return g.GeometryParameter((g.GeometryScalarLaw(family, values, conversion),), (1,))


def plan() -> g.DatasetGeometryPlan:
    return g.DatasetGeometryPlan(
        parameter("normal", (96.0, 8.0), "nearest-even"),
        parameter("uniform", (2.0, 9.0), "floor"),
        parameter("beta", (2.0, 3.0, 0.5, 0.9), "identity"),
        16,
        8,
        "all-features-active",
    )


def test_exact_raw_conversions_and_geometry_binding() -> None:
    template = p.LinearRecipe(noise_ratio=0.5)
    sample = g.sample_dataset_geometry(template, plan(), seed=71, task_id=4)
    assert sample.status == "ready"
    assert sample.task is not None
    a, b, c = sample.draws
    assert a.value == round(a.raw)
    assert b.value == int(b.raw)
    assert 0.5 <= c.value <= 0.9
    assert sample.task.rows == a.value
    assert sample.task.features == sample.task.active_features == b.value
    assert sample.task.context_rows == int(a.value * c.value)
    assert sample.task.noise_ratio == 0.5
    assert (
        g.verify_dataset_geometry(
            json.loads(json.dumps(asdict(sample))), template, plan(), seed=71, task_id=4
        )
        == sample
    )
    raw = json.loads(json.dumps(asdict(sample)))
    raw["draws"][0]["raw"] += 1
    with pytest.raises(ValueError, match="differs"):
        g.verify_dataset_geometry(raw, template, plan(), seed=71, task_id=4)


def test_invalid_normal_count_retains_all_draws_without_retry_or_clipping() -> None:
    controls = replace(plan(), rows=parameter("normal", (-100.0, 0.001), "floor"))
    sample = g.sample_dataset_geometry(p.LinearRecipe(), controls, seed=3, task_id=2)
    assert sample.status == "refused"
    assert sample.task is None
    assert len(sample.draws) == 3
    assert sample.draws[0].value < 0
    template = g.RunRequest(p.LinearRecipe(), seed=0, count=1, max_seconds=20, max_bytes=1024**2)
    with pytest.raises(ValueError, match="refused"):
        g.dataset_geometry_request(template, sample)


def test_law_choice_and_value_streams_are_separate_and_replayable() -> None:
    catalog = g.GeometryParameter(
        (
            g.GeometryScalarLaw("normal", (96.0, 8.0), "nearest-even"),
            g.GeometryScalarLaw("uniform", (64.0, 128.0), "floor"),
            g.GeometryScalarLaw("beta", (2.0, 2.0, 64.0, 128.0), "floor"),
        ),
        (1, 2, 1),
    )
    controls = replace(plan(), rows=catalog)
    samples = [
        g.sample_dataset_geometry(p.LinearRecipe(), controls, seed=3, task_id=i) for i in range(32)
    ]
    assert {s.draws[0].law.family for s in samples} == {"normal", "uniform", "beta"}
    for i, sample in enumerate(samples):
        assert sample == g.sample_dataset_geometry(p.LinearRecipe(), controls, seed=3, task_id=i)
        changed = replace(controls, features=parameter("uniform", (10.0, 20.0), "floor"))
        other = g.sample_dataset_geometry(p.LinearRecipe(), changed, seed=3, task_id=i)
        assert other.draws[0] == sample.draws[0]
        assert other.draws[2] == sample.draws[2]


@pytest.mark.parametrize(("kind", "classes"), [("regression", 0), ("binary", 2), ("multiclass", 3)])
def test_sampled_family_request_save_reload_online_and_origin_receipt(
    tmp_path: Path, kind: Literal["regression", "binary", "multiclass"], classes: int
) -> None:
    task = p.LinearRecipe(task_type=kind, classes=classes)
    proposal = g.sample_dataset_geometry(task, plan(), seed=71, task_id=4)
    template = g.RunRequest(
        task,
        seed=99,
        count=1,
        max_seconds=30,
        max_bytes=8 * 1024**2,
        sampling=g.RecipeSampling("polynomial"),
    )
    request = g.dataset_geometry_request(template, proposal)
    assert request.start == 4
    assert request.seed == 71
    assert request.sampling == template.sampling
    assert request.count == 1
    assert request.recipe == proposal.task
    summary = g.run_generation(request, tmp_path)
    assert summary.completed == 1
    saved = next(g.load_group(next(tmp_path.rglob("data-*.zip"))))
    with g.OnlineDatasetStream(request) as stream:
        item = next(stream)
        assert torch.equal(item.task.inputs, saved.inputs)
        assert torch.equal(item.task.targets, saved.targets)
        stream.acknowledge(item.task_id, used_for_training=False)
    assert saved.task_type == kind
    with pytest.raises(ValueError, match="replay"):
        g.dataset_geometry_request(template, replace(proposal, reason="tampered"))


@pytest.mark.parametrize(
    ("family", "values"),
    [("normal", (0.0, 0.0)), ("uniform", (2.0, 1.0)), ("beta", (0.0, 1.0, 0.0, 1.0))],
)
def test_invalid_laws(family: str, values: tuple[float, ...]) -> None:
    with pytest.raises(ValueError, match="positive"):
        g.GeometryScalarLaw(family, values, "floor")
