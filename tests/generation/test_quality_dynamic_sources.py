"""Fresh converted and non-fitted native sources retain per-attempt custody."""

import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.generation.lib.requests import generate_requested, record_matches


def converted_source() -> g.RunRequest:
    function = p.JointFunctionPrior(functions="disc", discretization_centers=2)
    source = p.ConvertedGraphRequest(
        p.CauchyGraphPrior(2, 1e100),
        (("a", "b", "c"), ()),
        ("no", "yes"),
        rows=32,
        context_rows=16,
        calibration_rows=16,
        subsample=False,
        width_prior=p.JointWidthPrior(1, 2),
        function_prior=function,
        root_prior=p.JointRootPrior(families=("gaussian",), function=function),
        converter_prior=p.CategoricalConverterPrior(
            modes=("softmax_disc",),
            function=function,
            embeddings=p.JointRootPrior(families=("gaussian",), function=function),
        ),
    )
    construction = g.GraphConstruction(
        json.dumps({"topology": "sampled-converted", "request": asdict(source)}), seed=8
    )
    return g.RunRequest(
        source.task(),
        seed=202,
        count=1,
        max_seconds=120,
        max_bytes=16 * 1024**2,
        construction=construction,
    )


def native_source(functions: str = "lin,gp") -> g.RunRequest:
    function = p.JointFunctionPrior(functions=functions, frequencies=4)
    source = p.NativeGraphRequest(
        ((), (0,)),
        (
            p.NativeDomainPrior(kinds=("continuous",), continuous_width=1),
            p.NativeDomainPrior(
                kinds=("categorical",),
                cardinalities=(2,),
                emissions=("softmax",),
                frequency_laws=("dirichlet",),
            ),
        ),
        ((0, 0),),
        (1, 0),
        rows=32,
        context_rows=16,
        calibration_rows=16,
        function_prior=function,
        root_prior=p.JointRootPrior(families=("gaussian",), function=function),
        mode="local",
    )
    fields = asdict(source)
    fields.pop("limits")
    construction = g.GraphConstruction(json.dumps({"topology": "sampled-native", **fields}), seed=8)
    return g.request_from_dict(
        {
            "construction": asdict(construction),
            "seed": 202,
            "count": 1,
            "max_seconds": 120,
            "max_bytes": 16 * 1024**2,
        }
    )


def test_converted_fresh_mechanisms_and_frozen_archive_matching(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from r0.modules.priors.lib import (
        categorical_converter_realization,
        converted_graph_materialization,
        tabicl_filter_backend,
    )

    request = g.source_quality_request(
        converted_source(), p.SourceQualityPolicy("kumo", max_attempts=2), retry_seed=73
    )
    task = generate_requested(request, 0)
    record = json.loads(task.recipe_json)
    assert record["quality_retry"]["version"] == "source-quality-retry-r0-v2"

    def fail(*args: object, **kwargs: object) -> Any:
        raise AssertionError("archive check refitted a mechanism or OOB forest")

    for module in (converted_graph_materialization, categorical_converter_realization):
        monkeypatch.setattr(module, "materialize_joint_function", fail)
        monkeypatch.setattr(module, "materialize_joint_root", fail)
    monkeypatch.setattr(tabicl_filter_backend, "fit_filter_forest", fail)
    assert record_matches(record, request, 0)
    assert request.construction is not None
    controls = json.loads(request.construction.controls_json)
    controls["source"]["construction"]["seed"] += 1
    wrong = replace(request, construction=g.GraphConstruction(json.dumps(controls), seed=73))
    assert not record_matches(record, wrong, 0)


def test_two_rejected_converted_attempts_have_distinct_constructions() -> None:
    request = g.source_quality_request(
        converted_source(),
        p.SourceQualityPolicy("op", signal_check=False, minimum_active_features=3, max_attempts=2),
        retry_seed=73,
    )
    task = generate_requested(request, 0)
    attempts = json.loads(task.recipe_json)["quality_retry"]["attempts"]
    assert len(attempts) == 2
    assert attempts[0]["source"]["recipe"]["initial"] != attempts[1]["source"]["recipe"]["initial"]
    assert attempts[0]["source"]["recipe"]["request"] == attempts[1]["source"]["recipe"]["request"]
    assert record_matches(json.loads(task.recipe_json), request, 0)


def test_native_nonfitted_subset_and_saved_online(tmp_path: Path) -> None:
    request = g.source_quality_request(
        native_source(), p.SourceQualityPolicy("a1", max_attempts=2), retry_seed=73
    )
    task = generate_requested(request, 0)
    assert record_matches(json.loads(task.recipe_json), request, 0)
    result = g.run_generation(request, tmp_path)
    assert result.completed == 1
    assert result.failed == 0
    saved = next(g.load_group(next(tmp_path.rglob("*.zip"))))
    assert saved.recipe_json == task.recipe_json
    with g.OnlineDatasetStream(request, workers=1) as stream:
        item = next(stream)
        assert item.task.recipe_json == saved.recipe_json
        assert torch.equal(item.task.inputs, saved.inputs)
        stream.acknowledge(item.task_id, used_for_training=False)
        assert stream.state_dict()["trained"] == 0
    assert g.run_generation(request, tmp_path).attempted == 0
    with pytest.raises(ValueError, match="fitted families require frozen adapter"):
        g.source_quality_request(native_source("mlp"), p.SourceQualityPolicy("a1"))


def observed_source(*, prune: bool = False) -> g.RunRequest:
    measurement = p.MeasurementObservationStage(
        (p.MeasurementStage("affine", (1,), (("scale", 0.0 if prune else 2.0), ("shift", 3.0))),)
    )
    sequence = p.ObservationSequence(
        (
            measurement,
            p.TargetNoiseObservationStage(p.TargetNoisePlan("symmetric-flip", probability=1)),
            p.MaskObservationStage(p.MissingnessPlan("mcar", (1,), probability=0)),
        )
    )
    return replace(
        converted_source(), observation=g.OrderedObservationRequest.from_sequence(sequence)
    )


def test_ordered_observation_before_quality_retains_truth_and_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    request = g.source_quality_request(
        observed_source(),
        p.SourceQualityPolicy("op", signal_check=False, max_attempts=1),
        retry_seed=73,
    )
    task = generate_requested(request, 0)
    assert task.observation_truth is not None
    assert torch.equal(task.inputs[:, 1], 2 * task.observation_truth.raw_inputs[:, 1] + 3)
    assert task.observation_truth.source_targets is not None
    assert torch.equal(task.targets, 1 - task.observation_truth.source_targets)
    p.validate_observation_sequence(task)
    from r0.modules.priors.lib import (
        categorical_converter_realization,
        converted_graph_materialization,
    )

    def fail(*args: object, **kwargs: object) -> Any:
        raise AssertionError("observed replay refitted a source mechanism")

    with monkeypatch.context() as patch:
        for module in (converted_graph_materialization, categorical_converter_realization):
            patch.setattr(module, "materialize_joint_function", fail)
            patch.setattr(module, "materialize_joint_root", fail)
        assert record_matches(json.loads(task.recipe_json), request, 0)
    result = g.run_generation(request, tmp_path)
    assert result.completed == 1
    assert result.failed == 0
    saved = next(g.load_group(next(tmp_path.rglob("*.zip"))))
    with g.OnlineDatasetStream(request, workers=1) as stream:
        item = next(stream)
        assert item.task.recipe_json == saved.recipe_json
        assert torch.equal(item.task.inputs, saved.inputs)
        stream.acknowledge(item.task_id, used_for_training=False)
    assert g.run_generation(request, tmp_path).attempted == 0


def test_observed_pruning_refuses_with_current_candidate_custody(tmp_path: Path) -> None:
    request = g.source_quality_request(
        observed_source(prune=True),
        p.SourceQualityPolicy("op", signal_check=False, max_attempts=2),
        retry_seed=73,
    )
    result = g.run_generation(request, tmp_path)
    assert result.completed == 0
    assert result.failed == 1
    sidecar = next(tmp_path.rglob("*-quality.json"))
    evidence = json.loads(sidecar.read_text())
    assert evidence["version"] == "quality-aborted-projection-v2"
    candidate = evidence["projection_candidate"]
    assert len(candidate["quality_retry"]["attempts"]) == 1
    assert candidate["quality_retry"]["attempts"][0]["columns"] == [0]
    with pytest.raises(ValueError, match="physical column projection"):
        record_matches(candidate, request, 0)
    assert g.run_generation(request, tmp_path).attempted == 0
    sidecar.unlink()
    with pytest.raises(ValueError, match="missing or changed"):
        g.run_generation(request, tmp_path)


def test_projection_abort_keeps_rejected_prefix(tmp_path: Path) -> None:
    request = g.source_quality_request(
        observed_source(prune=True), p.SourceQualityPolicy("kumo", max_attempts=6), retry_seed=73
    )
    result = g.run_generation(request, tmp_path)
    assert result.failed == 1
    evidence = json.loads(next(tmp_path.rglob("*-quality.json")).read_text())
    assert evidence["version"] == "quality-aborted-projection-v2"
    assert evidence["attempt"] > 0
    assert len(evidence["prefix"]["quality_retry"]["attempts"]) == evidence["attempt"]
    assert (
        len(evidence["projection_candidate"]["quality_retry"]["attempts"])
        == evidence["attempt"] + 1
    )
    assert g.run_generation(request, tmp_path).attempted == 0
