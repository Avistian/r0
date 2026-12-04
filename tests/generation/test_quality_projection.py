"""The new v3 opt-in removes columns after source observations without changing labels."""

import json
from pathlib import Path

import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.generation.lib.requests import generate_requested, record_matches


def test_projected_dynamic_saved_online_and_frozen_match(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    template = g.request_from_dict(
        json.loads(Path("configs/generation/quality-dynamic-projection-refusal.json").read_text())
    )
    assert template.construction is not None
    controls = json.loads(template.construction.controls_json)
    source = g.request_from_dict(controls["source"])
    request = g.source_quality_request(
        source,
        p.SourceQualityPolicy("op", signal_check=False, max_attempts=2),
        retry_seed=73,
        project_observed_columns=True,
    )
    task = generate_requested(request, 0)
    assert task.inputs.shape == (32, 1)
    assert task.observation_truth is not None
    assert task.observation_truth.raw_inputs.shape == (32, 2)
    assert task.observation_truth.source_targets is not None
    assert torch.equal(task.targets, 1 - task.observation_truth.source_targets)
    assert task.probabilities is None
    with pytest.raises(ValueError, match="before attaching quality custody"):
        p.project_observation_columns(task, (0,))
    from r0.modules.priors.lib import (
        categorical_converter_realization,
        converted_graph_materialization,
    )

    def fail(*args: object, **kwargs: object):
        raise AssertionError("projection replay refitted a source mechanism")

    with monkeypatch.context() as patch:
        for module in (converted_graph_materialization, categorical_converter_realization):
            patch.setattr(module, "materialize_joint_function", fail)
            patch.setattr(module, "materialize_joint_root", fail)
        assert record_matches(json.loads(task.recipe_json), request, 0)
    assert task.feature_schema[0].kind == "categorical"
    assert task.feature_schema[0].vocabulary == ("a", "b", "c")
    assert json.loads(task.recipe_json)["quality_retry"]["accepted"] is True
    result = g.run_generation(request, tmp_path)
    assert result.completed == 1
    assert result.failed == 0
    saved = next(g.load_group(next(tmp_path.rglob("*.zip"))))
    with g.OnlineDatasetStream(request, workers=1) as stream:
        item = next(stream)
        assert item.task.recipe_json == saved.recipe_json
        assert torch.equal(item.task.inputs, saved.inputs)
        stream.acknowledge(item.task_id, used_for_training=False)
        assert stream.state_dict()["trained"] == 0
    assert g.run_generation(request, tmp_path).attempted == 0


def test_terminal_stage_limit_preserves_current_refused_candidate():
    from dataclasses import replace

    from r0.modules.generation.lib.quality_failure import QualityRetryAborted, bound_abort

    template = g.request_from_dict(
        json.loads(Path("configs/generation/quality-dynamic-projection-refusal.json").read_text())
    )
    assert template.construction is not None
    controls = json.loads(template.construction.controls_json)
    source = g.request_from_dict(controls["source"])
    assert type(source.observation) is g.OrderedObservationRequest
    stages = source.observation.sequence().stages
    capped = p.ObservationSequence((*(stages[0] for _ in range(63)), stages[-1]))
    source = replace(source, observation=g.OrderedObservationRequest.from_sequence(capped))
    request = g.source_quality_request(
        source,
        p.SourceQualityPolicy("op", signal_check=False, max_attempts=1),
        retry_seed=73,
        project_observed_columns=True,
    )
    with pytest.raises(QualityRetryAborted) as caught:
        generate_requested(request, 0)
    evidence = caught.value.evidence
    assert evidence["version"] == "quality-aborted-projection-v2"
    assert evidence["attempt"] == 0
    assert "bounded typed observation sequence" in evidence["message"]
    assert evidence["projection_candidate"]["quality_retry"]["accepted"] is True
    bound_abort(evidence, request, 0)


def test_accepted_masked_no_pruning_omits_source_posterior():
    from dataclasses import replace

    template = g.request_from_dict(
        json.loads(Path("configs/generation/quality-dynamic-observed.json").read_text())
    )
    assert template.construction is not None
    source = g.request_from_dict(json.loads(template.construction.controls_json)["source"])
    observation = g.OrderedObservationRequest.from_sequence(
        p.ObservationSequence(
            (
                p.MaskObservationStage(p.MissingnessPlan("mcar", (1,), probability=0.5)),
                p.ImputationObservationStage((p.ImputationSpec(1),)),
            )
        )
    )
    source = replace(source, observation=observation)
    request = g.source_quality_request(
        source,
        p.SourceQualityPolicy("op", signal_check=False, max_attempts=1),
        retry_seed=73,
        project_observed_columns=True,
    )
    task = generate_requested(request, 0)
    receipt = json.loads(task.recipe_json)["quality_retry"]
    assert receipt["accepted"] is True
    assert receipt["attempts"][0]["columns"] == [0, 1]
    assert task.inputs.shape == (32, 2)
    assert task.probabilities is None
    assert task.observation_truth is not None
    assert task.observation_truth.source_probabilities is not None
    assert (
        json.loads(task.observation_truth.record_json)["stages"][-1]["kind"] == "column-projection"
    )
    assert record_matches(json.loads(task.recipe_json), request, 0)
