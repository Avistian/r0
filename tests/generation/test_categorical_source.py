"""Per-table selection oracle, heterogeneous archives, failure retention and resume."""

import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.generation.lib.requests import generate_requested, record_matches
from r0.modules.priors.lib.outer_selection import unwrap_source_selection


def source(family: str, features: int = 1):
    return g.RunRequest(
        p.LinearRecipe(
            rows=16, context_rows=8, features=features, signal_features=1, active_features=1
        ),
        seed=1,
        count=1,
        max_seconds=30,
        max_bytes=8_000_000,
        sampling=g.RecipeSampling(family),
    )


def request(count: int = 8):
    return g.categorical_source_request(
        (
            ("linear", 7, source("linear")),
            ("polynomial", 3, source("polynomial", 2)),
            ("disabled", 0, source("rff")),
        ),
        seed=57,
        selector_seed=30,
        count=count,
        group_size=4,
    )


def test_integer_selector_is_task_addressed_not_a_fixed_quota():
    run = request(100_000_000)
    counts = {"linear": 0, "polynomial": 0}
    for task_id in [99_999_999, 0, 7, 2, 101]:
        selected, receipt = g.select_categorical_request(run, task_id)
        oracle = np.random.Generator(
            np.random.PCG64(np.random.SeedSequence([0x4F55544552, 30, 57, task_id]))
        )
        ticket = int(oracle.integers(10))
        expected = "linear" if ticket < 7 else "polynomial"
        assert receipt["ticket"] == ticket
        assert receipt["selected"] == expected
        assert selected.start == task_id
        assert selected.seed == 57
        assert selected.sampling is not None
        assert selected.sampling.family == expected
        assert (
            g.select_categorical_request(replace(run, start=task_id, count=1), task_id)[1]
            == receipt
        )
    for i in range(20):
        counts[g.select_categorical_request(run, i)[1]["selected"]] += 1
    assert counts != {"linear": 14, "polynomial": 6}
    assert len(json.dumps(asdict(run))) < 20000
    assert g.request_from_dict(asdict(run)) == run
    plan = g.CoveragePlan((g.CoverageStratum("outer", replace(run, count=1)),), total=100_000_000)
    assert g.coverage_allocations(g.coverage_plan_from_json(plan.to_json()))[0].count == 100_000_000


def test_generated_choice_matches_source_and_rejects_tamper():
    run = request()
    for task_id in range(4):
        selected, receipt = g.select_categorical_request(run, task_id)
        task = generate_requested(run, task_id)
        expected = generate_requested(selected, task_id)
        assert torch.equal(task.inputs, expected.inputs)
        assert torch.equal(task.targets, expected.targets)
        assert task.source_task_id == expected.source_task_id
        assert unwrap_source_selection(task).recipe_json == expected.recipe_json
        raw = json.loads(task.recipe_json)
        assert record_matches(raw, run, task_id)
        assert p.explain_generation(task, [0])["episode_id"] == task.episode_id
        raw["outer_selection"]["ticket"] = -1
        assert not record_matches(raw, run, task_id)
        with pytest.raises(ValueError, match="replay"):
            p.explain_generation(replace(task, recipe_json=json.dumps(raw)), [0])
        assert receipt["selected"] != "disabled"


def test_grouped_archive_resume_and_changed_policy(tmp_path: Path):
    run = request()
    result = g.run_generation(run, tmp_path)
    assert result.completed == 8
    paths = sorted(tmp_path.rglob("data-*.zip"))
    before = [hashlib.sha256(path.read_bytes()).hexdigest() for path in paths]
    assert g.run_generation(g.request_from_dict(asdict(run)), tmp_path).attempted == 0
    assert before == [hashlib.sha256(path.read_bytes()).hexdigest() for path in paths]
    seen: set[str] = set()
    for path in paths:
        for task in g.load_group(path):
            raw = json.loads(task.recipe_json)
            seen.add(raw["outer_selection"]["selected"])
            assert record_matches(raw, run, raw["task_id"])
            p.explain_generation(task, [0])
    assert seen == {"linear", "polynomial"}
    parallel = tmp_path / "other-grouping"
    assert g.run_generation(replace(run, group_size=2), parallel, workers=2).completed == 8
    serial_records = {
        json.loads(t.recipe_json)["task_id"]: t.recipe_json
        for path in paths
        for t in g.load_group(path)
    }
    parallel_records = {
        json.loads(t.recipe_json)["task_id"]: t.recipe_json
        for path in parallel.rglob("data-*.zip")
        for t in g.load_group(path)
    }
    assert serial_records == parallel_records
    assert run.construction is not None
    altered = replace(run, construction=replace(run.construction, seed=31))
    with pytest.raises(ValueError, match="configuration changed"):
        g.run_generation(altered, tmp_path)


@pytest.mark.parametrize("weights", [(0, 0), (True, 3), (-1, 3), (10**9 + 1, 3)])
def test_bad_weights(weights: Any):
    with pytest.raises(ValueError, match="weights"):
        g.categorical_source_request(
            (("a", weights[0], source("linear")), ("b", weights[1], source("rff"))), seed=0, count=2
        )


def test_no_nested_or_unqualified_sources():
    with pytest.raises(ValueError, match="nested"):
        g.categorical_source_request((("nested", 1, request(1)),), seed=0, count=2)
    with pytest.raises(ValueError, match="fresh"):
        g.categorical_source_request(
            (("fixed", 1, replace(source("linear"), sampling=None)),), seed=0, count=2
        )
    unqualified = g.categorical_source_request(
        (("fixed", 1, replace(source("linear"), sampling=None)),),
        seed=0,
        count=1,
        require_fresh=False,
    )
    with pytest.raises(ValueError, match="independent-source"):
        g.CoveragePlan((g.CoverageStratum("outer", unqualified),), total=2)


@pytest.mark.parametrize(
    "preset",
    [
        "sampled-population-forest-cpu",
        "correlated-probability-forest-cpu",
        "sampled-observations-cpu",
        "structure-coupled-tree-ensemble-cpu",
    ],
)
def test_source_compositions_and_guarded_resume(preset: str, tmp_path: Path):
    raw = json.loads((Path("configs/generation") / (preset + ".json")).read_text())
    raw["count"] = 1
    component = g.request_from_dict(raw)
    run = g.categorical_source_request((("source", 1, component),), seed=57, count=2, group_size=2)
    result = g.run_guarded(run, tmp_path)
    assert result.returncode == 0, result.stderr
    for archive in tmp_path.rglob("data-*.zip"):
        for task in g.load_group(archive):
            raw_task = json.loads(task.recipe_json)
            if preset == "correlated-probability-forest-cpu":
                assert task.probabilities is not None
                with pytest.raises(ValueError, match="complete source replay"):
                    replace(task, probabilities=torch.zeros_like(task.probabilities))
            effective, _ = g.select_categorical_request(run, raw_task["task_id"])
            restored = unwrap_source_selection(task)
            if effective.observation is not None:
                restored = effective.observation.validate(restored, p.CausalLimits())
            p.explain_generation(restored, [0])
    again = g.run_guarded(run, tmp_path)
    assert again.returncode == 0, again.stderr
    assert again.summary is not None
    assert again.summary["generated"] == 0


def test_failures_do_not_redraw_components(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from r0.modules.generation.lib import requests

    run = request()
    expected = {
        i for i in range(8) if g.select_categorical_request(run, i)[1]["selected"] == "polynomial"
    }
    assert expected
    real = requests.generate_task
    seen: list[int] = []

    def fail(recipe: p.Recipe, *, seed: int, task_id: int, device: str):
        if isinstance(recipe, p.PolynomialRecipe):
            seen.append(task_id)
            raise ValueError("retained synthetic failure")
        return real(recipe, seed=seed, task_id=task_id, device=device)

    monkeypatch.setattr(requests, "generate_task", fail)
    result = g.run_generation(run, tmp_path)
    assert result.failed == len(expected)
    assert set(seen) == expected
    seen.clear()
    again = g.run_generation(run, tmp_path, retry_failed=True)
    assert again.failed == len(expected)
    assert set(seen) == expected


def test_large_family_mix_roundtrips_and_uses_same_integer_law(tmp_path: Path):
    components = tuple((f"family-{i:03d}", i + 1, source("linear")) for i in range(144))
    run = g.categorical_source_request(components, seed=57, count=1)
    selected, receipt = g.select_categorical_request(run, 0)
    oracle = np.random.Generator(np.random.PCG64(np.random.SeedSequence([0x4F55544552, 0, 57, 0])))
    ticket = int(oracle.integers(sum(range(1, 145))))
    assert receipt["ticket"] == ticket
    expected_index = next(i for i in range(144) if (i + 1) * (i + 2) // 2 > ticket)
    assert receipt["selected"] == f"family-{expected_index:03d}"
    assert g.run_generation(g.request_from_dict(asdict(run)), tmp_path).completed == 1
    saved = next(g.load_group(next(tmp_path.rglob("data-*.zip"))))
    assert unwrap_source_selection(saved).recipe_json == generate_requested(selected, 0).recipe_json
    assert record_matches(json.loads(saved.recipe_json), run, 0)
    with pytest.raises(ValueError, match="weights"):
        g.categorical_source_request(
            tuple((f"family-{i:03d}", 1, source("linear")) for i in range(257)), seed=57, count=1
        )
