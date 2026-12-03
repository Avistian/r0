"""Categorical selection retains selected quality outcomes through public delivery."""

import hashlib
import json
from pathlib import Path

import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p


def quality_source(*, minimum_active_features: int = 1):
    source = g.RunRequest(
        p.LinearRecipe(rows=16, context_rows=8, features=2, signal_features=2, active_features=2),
        seed=3,
        count=1,
        max_seconds=30,
        max_bytes=8_000_000,
    )
    return g.source_quality_request(
        source,
        p.SourceQualityPolicy(
            "op",
            signal_check=False,
            minimum_active_features=minimum_active_features,
            max_attempts=2,
        ),
        retry_seed=17,
    )


def mixture(component: g.RunRequest):
    return g.categorical_source_request(
        (("quality", 1, component),),
        seed=21,
        count=1,
        selector_seed=8,
        max_seconds=30,
        max_bytes=16_000_000,
        require_fresh=False,
    )


def test_selected_quality_success_matches_saved_online_and_resume(tmp_path: Path):
    request = mixture(quality_source())
    result = g.run_generation(request, tmp_path)
    assert (result.completed, result.failed) == (1, 0)
    saved = next(g.load_group(next(tmp_path.rglob("data-*.zip"))))
    record = json.loads(saved.recipe_json)
    assert record["outer_selection"]["selected"] == "quality"
    assert record["quality_retry"]["accepted"] is True
    with g.OnlineDatasetStream(request) as stream:
        item = next(stream)
        assert item.accepted_by_source is True
        assert item.task.recipe_json == saved.recipe_json
        assert torch.equal(item.task.inputs, saved.inputs)
        assert torch.equal(item.task.targets, saved.targets)
        stream.acknowledge(item.task_id, used_for_training=False)
    assert g.run_generation(request, tmp_path).attempted == 0


def test_selected_quality_abort_retains_both_request_layers_and_resumes(tmp_path: Path):
    source = g.RunRequest(
        p.LinearRecipe(
            rows=64,
            context_rows=32,
            features=2,
            signal_features=2,
            active_features=2,
            noise_ratio=1e308,
        ),
        seed=3,
        count=1,
        max_seconds=30,
        max_bytes=8_000_000,
    )
    quality = g.source_quality_request(
        source, p.SourceQualityPolicy("op", signal_check=False, max_attempts=2), retry_seed=17
    )
    request = mixture(quality)
    result = g.run_generation(request, tmp_path)
    assert (result.completed, result.failed) == (0, 1)
    sidecar = next(tmp_path.rglob("*-quality.json"))
    evidence = json.loads(sidecar.read_text())
    assert evidence["version"] == "categorical-quality-aborted-v1"
    assert evidence["outer_selection"]["selected"] == "quality"
    assert evidence["failure"]["attempt"] == 0
    assert evidence["failure"]["prefix"] is None
    assert evidence["failure"]["request_sha256"] != evidence["request_sha256"]
    with g.OnlineDatasetStream(request) as stream:
        with pytest.raises(ValueError, match="source quality run aborted") as caught:
            next(stream)
        assert json.loads(json.dumps(caught.value.__dict__["evidence"])) == evidence
    assert g.run_generation(request, tmp_path).attempted == 0


@pytest.mark.parametrize(
    "corruption", ["outer-selection", "outer-hash", "inner-hash", "inner-prefix"]
)
def test_resume_rejects_rechecksummed_cross_layer_abort_corruption(tmp_path: Path, corruption: str):
    source = g.RunRequest(
        p.LinearRecipe(
            rows=64,
            context_rows=32,
            features=2,
            signal_features=2,
            active_features=2,
            noise_ratio=1e308,
        ),
        seed=3,
        count=1,
        max_seconds=30,
        max_bytes=8_000_000,
    )
    request = mixture(
        g.source_quality_request(
            source, p.SourceQualityPolicy("op", signal_check=False, max_attempts=2), retry_seed=17
        )
    )
    assert g.run_generation(request, tmp_path).failed == 1
    sidecar = next(tmp_path.rglob("*-quality.json"))
    payload = json.loads(sidecar.read_text())
    if corruption == "outer-selection":
        payload["outer_selection"]["selected"] = "another-component"
    elif corruption == "outer-hash":
        payload["request_sha256"] = "0" * 64
    elif corruption == "inner-hash":
        payload["failure"]["request_sha256"] = "0" * 64
    else:
        payload["failure"]["prefix"] = {}
    data = json.dumps(payload).encode()
    sidecar.write_bytes(data)
    log = next(tmp_path.rglob("failures-*.jsonl"))
    events = [json.loads(line) for line in log.read_text().splitlines()]
    for event in events:
        if event.get("evidence", {}).get("path") == sidecar.name:
            event["evidence"]["sha256"] = hashlib.sha256(data).hexdigest()
            event["evidence"]["size_bytes"] = len(data)
    log.write_text("".join(json.dumps(event) + "\n" for event in events))
    with pytest.raises(
        ValueError,
        match="categorical quality abort|quality abort request identity|first-attempt abort",
    ):
        g.run_generation(request, tmp_path)


def test_selected_exhaustion_remains_delivered_but_cannot_be_acknowledged_as_trained(
    tmp_path: Path,
):
    request = mixture(quality_source(minimum_active_features=3))
    result = g.run_generation(request, tmp_path)
    assert (result.completed, result.failed) == (1, 0)
    saved = next(g.load_group(next(tmp_path.rglob("data-*.zip"))))
    receipt = json.loads(saved.recipe_json)["quality_retry"]
    assert receipt["exhausted"]
    assert not receipt["accepted"]
    assert len(receipt["attempts"]) == 2
    with g.OnlineDatasetStream(request) as stream:
        item = next(stream)
        assert item.accepted_by_source is False
        assert item.task.recipe_json == saved.recipe_json
        with pytest.raises(ValueError, match="exhausted|accepted"):
            stream.acknowledge(item.task_id, used_for_training=True)
        stream.acknowledge(item.task_id, used_for_training=False)
        assert stream.state_dict()["trained"] == 0
    assert g.run_generation(request, tmp_path).attempted == 0


def test_fresh_mixture_accepts_sampled_quality_source_but_refuses_frozen_source(tmp_path: Path):
    sampled = g.RunRequest(
        p.LinearRecipe(rows=16, context_rows=8, features=2, signal_features=2, active_features=2),
        seed=3,
        count=1,
        max_seconds=30,
        max_bytes=8_000_000,
        sampling=g.RecipeSampling("linear"),
    )
    quality = g.source_quality_request(sampled, p.SourceQualityPolicy("op", signal_check=False))
    request = g.categorical_source_request(
        (("fresh", 1, quality),), seed=21, count=1, max_seconds=30
    )
    assert g.run_generation(request, tmp_path).completed == 1
    with pytest.raises(ValueError, match="fresh source mechanisms"):
        g.categorical_source_request((("frozen", 1, quality_source()),), seed=21, count=1)


def test_selected_observed_quality_preserves_source_seed_and_truth(tmp_path: Path):
    quality = g.request_from_dict(
        json.loads(Path("configs/generation/quality-dynamic-observed.json").read_text())
    )
    request = mixture(quality)
    result = g.run_generation(request, tmp_path)
    assert (result.completed, result.failed) == (1, 0)
    saved = next(g.load_group(next(tmp_path.rglob("data-*.zip"))))
    assert saved.observation_truth is not None
    record = json.loads(saved.recipe_json)
    assert record["quality_retry"]["seed"] == request.seed
    assert record["seed"] != request.seed
    with g.OnlineDatasetStream(request) as stream:
        item = next(stream)
        assert item.task.recipe_json == saved.recipe_json
        assert item.task.observation_truth is not None
        assert torch.equal(
            item.task.observation_truth.raw_inputs, saved.observation_truth.raw_inputs
        )
        stream.acknowledge(item.task_id, used_for_training=False)
    assert g.run_generation(request, tmp_path).attempted == 0


def test_online_abort_keeps_selector_evidence_and_unadvanced_cursor():
    source = g.RunRequest(
        p.LinearRecipe(
            rows=64,
            context_rows=32,
            features=2,
            signal_features=2,
            active_features=2,
            noise_ratio=1e308,
        ),
        seed=3,
        count=1,
        max_seconds=30,
        max_bytes=8_000_000,
    )
    request = mixture(
        g.source_quality_request(
            source, p.SourceQualityPolicy("op", signal_check=False, max_attempts=2), retry_seed=17
        )
    )
    with g.OnlineDatasetStream(request) as stream:
        initial = stream.state_dict()
        with pytest.raises(ValueError, match="source quality run aborted") as caught:
            next(stream)
        evidence = caught.value.__dict__["evidence"]
        assert evidence["version"] == "categorical-quality-aborted-v1"
        assert evidence["outer_selection"]["selected"] == "quality"
        assert evidence["failure"]["attempt"] == 0
        assert stream.state_dict() == initial
    with g.OnlineDatasetStream(request, state=g.OnlineStreamState.from_dict(initial)) as resumed:
        with pytest.raises(ValueError, match="source quality run aborted") as again:
            next(resumed)
        assert again.value.__dict__["evidence"] == evidence


@pytest.mark.parametrize("family", ["native", "converted"])
def test_default_fresh_mixture_delivers_distinct_addressed_quality_mechanisms(
    tmp_path: Path, family: str
):
    quality = g.request_from_dict(
        json.loads(Path(f"configs/generation/quality-dynamic-{family}.json").read_text())
    )
    request = g.categorical_source_request(
        (("quality", 1, quality),), seed=21, count=2, max_seconds=60, max_bytes=32_000_000
    )
    report = g.run_generation(request, tmp_path)
    assert (report.completed, report.failed) == (2, 0)
    saved = [task for path in sorted(tmp_path.rglob("data-*.zip")) for task in g.load_group(path)]
    assert len({task.source_task_id for task in saved}) == 2
    mechanisms = [
        json.loads(task.recipe_json)["quality_retry"]["attempts"][0]["source"]["recipe"]
        for task in saved
    ]
    assert mechanisms[0]["initial"] != mechanisms[1]["initial"]
    assert g.run_generation(request, tmp_path).attempted == 0
