"""Public fixed-shape generation, archive matching and explicit retry exhaustion."""

import json
from dataclasses import asdict, replace
from typing import Any, cast

import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.generation.lib.requests import generate_requested, record_matches
from r0.modules.priors.lib.source_quality import SourceQualityPolicy


def request(policy: SourceQualityPolicy, *, sampled: bool = False) -> Any:
    source = g.RunRequest(
        p.LinearRecipe(rows=64, context_rows=32, features=2, signal_features=2, active_features=2),
        seed=3,
        count=1,
        max_seconds=20,
        max_bytes=8 * 1024**2,
        sampling=g.RecipeSampling("linear") if sampled else None,
    )
    controls = {
        "topology": "source-quality-retry",
        "version": "source-quality-retry-r0-v1",
        "task": asdict(source.recipe),
        "source": asdict(source),
        "policy": asdict(policy),
    }
    return replace(
        source, construction=g.GraphConstruction(json.dumps(controls), seed=42), sampling=None
    )


def test_public_retry_replay_identity_and_exhaustion() -> None:
    req = request(
        SourceQualityPolicy("op", signal_check=False, minimum_active_features=3, max_attempts=3)
    )
    task = generate_requested(req, 0)
    record = json.loads(task.recipe_json)
    receipt = record["quality_retry"]
    assert receipt["exhausted"]
    assert not receipt["accepted"]
    assert len(receipt["attempts"]) == 3
    assert len({a["source"]["seed"] for a in receipt["attempts"]}) == 3
    assert task.inputs.shape == (64, 2)
    assert record_matches(record, req, 0)
    assert not record_matches(record, req, 1)
    assert not record_matches(record, replace(req, seed=4), 0)
    changed = json.loads(task.recipe_json)
    changed["quality_retry"]["attempts"][0]["reason"] = "accepted"
    assert not record_matches(changed, req, 0)
    repeated = generate_requested(req, 0)
    assert torch.equal(task.inputs, repeated.inputs)
    assert task.recipe_json == repeated.recipe_json


def test_acceptance_disabled_signal_and_original_unfiltered_request() -> None:
    req = request(SourceQualityPolicy("op", signal_check=False))
    task = generate_requested(req, 0)
    assert json.loads(task.recipe_json)["quality_retry"]["accepted"]
    assert record_matches(json.loads(task.recipe_json), req, 0)
    plain = replace(req, construction=None)
    assert "quality_retry" not in json.loads(generate_requested(plain, 0).recipe_json)


def test_nested_construction_refused_without_generation() -> None:
    req = request(SourceQualityPolicy("op", signal_check=False))
    assert req.construction is not None
    controls = json.loads(req.construction.controls_json)
    controls["source"]["construction"] = asdict(req.construction)
    with pytest.raises(ValueError, match="no nested construction"):
        replace(req, construction=g.GraphConstruction(json.dumps(controls), seed=42))


def test_saved_online_and_sampled_source(tmp_path: Any) -> None:
    req = request(SourceQualityPolicy("op", signal_check=False))
    controls = json.loads(req.construction.controls_json)
    controls["source"]["sampling"] = {"family": "polynomial", "profile": "broad-v1"}
    req = replace(req, construction=g.GraphConstruction(json.dumps(controls), seed=42))
    expected = generate_requested(req, 0)
    assert record_matches(json.loads(expected.recipe_json), req, 0)
    result = g.run_generation(req, tmp_path)
    assert result.completed == 1
    assert result.failed == 0
    saved = next(g.load_group(next(tmp_path.rglob("*.zip"))))
    assert saved.recipe_json == expected.recipe_json
    assert torch.equal(saved.inputs, expected.inputs)
    with g.OnlineDatasetStream(req, workers=1) as stream:
        item = next(stream)
        assert item.accepted_by_source is True
        assert item.task.recipe_json == expected.recipe_json
        assert torch.equal(item.task.inputs, expected.inputs)
        stream.acknowledge(item.task_id, used_for_training=False)
        assert stream.state_dict()["trained"] == 0
    assert g.run_generation(req, tmp_path).attempted == 0


def test_native_fixed_source_and_frozen_filter_custody(monkeypatch: pytest.MonkeyPatch) -> None:
    from r0.modules.priors.lib import tabicl_filter_backend

    recipe = p.NativeCausalRecipe(
        p.LinearRecipe(rows=128, context_rows=64, features=1, signal_features=1, active_features=1),
        (
            p.NativeCausalNode(
                p.FunctionalCausalNode(
                    (), p.FrozenLinearFunction(((1.0,),)), p.JointRootBase("gaussian", 1)
                )
            ),
            p.NativeCausalNode(p.FunctionalCausalNode((0,), p.FrozenLinearFunction(((1.0,),)))),
        ),
        ((0, 0),),
        (1, 0),
    )
    req = request(SourceQualityPolicy("a1", max_attempts=2))
    controls = json.loads(req.construction.controls_json)
    controls["source"]["recipe"] = asdict(recipe)
    controls["task"] = asdict(recipe)
    req = replace(
        req, recipe=recipe, construction=g.GraphConstruction(json.dumps(controls), seed=42)
    )
    task = generate_requested(req, 0)
    assert json.loads(task.recipe_json)["quality_retry"]["accepted"]

    def fail(*args: object, **kwargs: object):
        raise AssertionError("archive matching refit quality forest")

    monkeypatch.setattr(tabicl_filter_backend, "fit_filter_forest", fail)
    assert record_matches(json.loads(task.recipe_json), req, 0)


def test_abort_retains_prior_rejections_and_sidecar(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from r0.modules.generation.lib import requests as module
    from r0.modules.generation.lib.quality_failure import QualityRetryAborted
    from r0.modules.generation.lib.quality_retry import attempt_identity

    req = request(
        SourceQualityPolicy("op", signal_check=False, minimum_active_features=3, max_attempts=3)
    )
    failed_seed, _ = attempt_identity(req, 0, 1)
    original = cast(Any, module)._generate_source

    def fail(source: Any, task_id: int):
        if source.seed == failed_seed:
            raise ValueError("authored second-attempt backend failure")
        return original(source, task_id)

    monkeypatch.setattr(module, "_generate_source", fail)
    with pytest.raises(QualityRetryAborted) as caught:
        generate_requested(req, 0)
    evidence = caught.value.evidence
    assert evidence["attempt"] == 1
    assert len(evidence["prefix"]["quality_retry"]["attempts"]) == 1
    result = g.run_generation(req, tmp_path)
    assert result.failed == 1
    assert result.completed == 0
    sidecar = next(tmp_path.rglob("*-quality.json"))
    assert json.loads(sidecar.read_text())["message"] == "authored second-attempt backend failure"
    assert g.run_generation(req, tmp_path).attempted == 0
    sidecar.unlink()
    with pytest.raises(ValueError, match="sidecar is missing"):
        g.run_generation(req, tmp_path)


def test_pruning_clears_posterior_and_raw_inspection_requires_source() -> None:
    req = request(SourceQualityPolicy("op", signal_check=False))
    controls = json.loads(req.construction.controls_json)
    recipe = p.FunctionalCausalRecipe(
        p.LinearRecipe(
            rows=64,
            context_rows=32,
            features=2,
            signal_features=2,
            active_features=2,
            task_type="binary",
            classes=2,
        ),
        (
            p.FunctionalCausalNode(
                (), p.FrozenLinearFunction(((0.0,), (1.0,))), p.JointRootBase("gaussian", 1)
            ),
            p.FunctionalCausalNode((0,), p.FrozenLinearFunction(((0.0, 1.0),))),
        ),
        ((0, 0), (0, 1)),
        ((1, 0),),
    )
    controls["source"]["recipe"] = asdict(recipe)
    controls["task"] = asdict(recipe)
    req = replace(
        req, recipe=recipe, construction=g.GraphConstruction(json.dumps(controls), seed=42)
    )
    task = generate_requested(req, 0)
    assert task.inputs.shape == (64, 1)
    assert task.probabilities is None
    assert record_matches(json.loads(task.recipe_json), req, 0)
    with pytest.raises(ValueError, match="selected source record"):
        p.explain_generation(task, [0])
