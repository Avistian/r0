"""Family observation pipelines must save, replay and retain authenticated traces."""

import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import Literal

import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p


@pytest.mark.parametrize(("kind", "classes"), [("regression", 0), ("binary", 2), ("multiclass", 3)])
@pytest.mark.parametrize("reverse", [False, True])
def test_ordered_family_generation_saves_the_observed_task(
    tmp_path: Path, kind: Literal["regression", "binary", "multiclass"], classes: int, reverse: bool
):
    sequence = p.ObservationSequence(
        (
            p.MeasurementObservationStage(
                (p.MeasurementStage("gaussian-noise", (0,), parameters=(("scale", 0.2),)),)
            ),
            p.MomentObservationStage((p.SupportMomentSpec(0),)),
        )
    )
    if reverse:
        sequence = p.ObservationSequence(tuple(reversed(sequence.stages)))
    request = g.dataset_family_request(
        task=p.LinearRecipe(task_type=kind, classes=classes),
        shape=p.TabICLShapeOptions(
            min_features=4,
            max_features=4,
            max_seq_len=32,
            min_train_size=0.5,
            max_train_size=0.5,
        ),
        mechanism={
            "sampling": {"family": "linear"},
            "observation": asdict(g.OrderedObservationRequest.from_sequence(sequence, seed=42)),
        },
        seed=739,
        count=1,
    )
    result = g.run_generation(request, tmp_path)
    failures = [p.read_text() for p in tmp_path.glob("groups/**/failures-*.jsonl")]
    assert result.completed == 1, failures
    assert result.failed == 0
    saved = next(g.load_group(next(tmp_path.glob("groups/**/*.zip"))))
    assert saved.observation_truth is not None
    from r0.modules.generation.lib.requests import generate_requested

    replay = generate_requested(request, 0)
    assert torch.equal(saved.inputs, replay.inputs)
    assert saved.recipe_json == replay.recipe_json
    assert g.explain_requested_task(request, saved, [0])["kind"] == "observation_sequence"
    forged = json.loads(saved.recipe_json)
    forged["family_sampling"]["construction_seed"] += 1
    with pytest.raises(ValueError, match="differ|replay"):
        g.explain_requested_task(request, replace(saved, recipe_json=json.dumps(forged)), [0])
    with pytest.raises(ValueError, match="differ|replay"):
        g.explain_requested_task(request, replace(saved, inputs=saved.inputs + 0.1), [0])


def test_ordered_family_trace_keeps_observation_stages(tmp_path: Path):
    sequence = p.ObservationSequence((p.MomentObservationStage((p.SupportMomentSpec(0),)),))
    request = g.dataset_family_request(
        task=p.LinearRecipe(),
        shape=p.TabICLShapeOptions(
            min_features=4, max_features=4, max_seq_len=32, min_train_size=0.5, max_train_size=0.5
        ),
        mechanism={
            "sampling": {"family": "linear"},
            "observation": asdict(g.OrderedObservationRequest.from_sequence(sequence)),
        },
        seed=739,
        count=1,
    )
    assert g.run_generation(request, tmp_path).completed == 1
    saved = next(g.load_group(next(tmp_path.glob("groups/**/*.zip"))))
    trace = g.explain_requested_task(request, saved, [0])
    assert trace["kind"] == "observation_sequence"
    assert any(node["id"].startswith("observation-stage-") for node in trace["nodes"])


@pytest.mark.parametrize("family", ["network/dense", "tree/soft"])
@pytest.mark.parametrize(("kind", "classes"), [("regression", 0), ("binary", 2), ("multiclass", 3)])
def test_mcar_family_trace_shows_missing_cells(
    tmp_path: Path, family: str, kind: Literal["regression", "binary", "multiclass"], classes: int
):
    mechanism = g.dataset_family_components()[family]["mechanism"]
    mechanism["observation"] = asdict(
        g.ObservationRequest(p.MissingnessPlan("mcar", (0,), probability=1.0))
    )
    request = g.dataset_family_request(
        task=p.LinearRecipe(task_type=kind, classes=classes),
        shape=p.TabICLShapeOptions(
            min_features=4, max_features=4, max_seq_len=32, min_train_size=0.5, max_train_size=0.5
        ),
        mechanism=mechanism,
        seed=419,
        count=1,
    )
    assert g.run_generation(request, tmp_path).completed == 1
    saved = next(g.load_group(next(tmp_path.glob("groups/**/*.zip"))))
    trace = g.explain_requested_task(request, saved, [0])
    observed = next(node for node in trace["nodes"] if node["id"] == "observed-inputs")
    assert observed["values"][0][0] is None
    probabilities = next(n for n in trace["nodes"] if n["id"] == "observation-probabilities")
    assert probabilities["parents"] == []  # MCAR is not caused by the target.
    assert observed["parents"] == ["observation-source-inputs", "observation-mask"]
    assert saved.missing_mask is not None
    with pytest.raises(ValueError, match="mask|replay|differ"):
        g.explain_requested_task(request, replace(saved, missing_mask=~saved.missing_mask), [0])


def test_saved_ordered_family_graph_worker(tmp_path: Path):
    from r0.modules.generation.lib.network_graph import network_graph

    sequence = p.ObservationSequence((p.MomentObservationStage((p.SupportMomentSpec(0),)),))
    request = g.dataset_family_request(
        task=p.LinearRecipe(),
        shape=p.TabICLShapeOptions(
            min_features=4, max_features=4, max_seq_len=32, min_train_size=0.5, max_train_size=0.5
        ),
        mechanism={
            "sampling": {"family": "linear"},
            "observation": asdict(g.OrderedObservationRequest.from_sequence(sequence)),
        },
        seed=739,
        count=1,
    )
    assert g.run_generation(request, tmp_path).completed == 1
    archive = next(tmp_path.glob("groups/**/*.zip"))
    saved = next(g.load_group(archive))
    response = network_graph(
        {"archive": str(archive), "task_id": 0, "episode_id": saved.episode_id, "indices": [0]}
    )
    assert response["status"] == "VALIDATED"
    assert response["graph"]["episode_id"] == saved.episode_id
    assert response["graph"]["kind"] == "observation_sequence"


def test_observed_family_mixture_keeps_graph_and_selection_binding(tmp_path: Path):
    from r0.modules.generation.lib.network_graph import network_graph

    sequence = p.ObservationSequence((p.MomentObservationStage((p.SupportMomentSpec(0),)),))
    family = g.dataset_family_request(
        task=p.LinearRecipe(),
        shape=p.TabICLShapeOptions(
            min_features=4, max_features=4, max_seq_len=32, min_train_size=0.5, max_train_size=0.5
        ),
        mechanism={
            "sampling": {"family": "linear"},
            "observation": asdict(g.OrderedObservationRequest.from_sequence(sequence)),
        },
        seed=739,
        count=1,
    )
    request = g.categorical_source_request((("observed", 1, family),), seed=739, count=1)
    assert g.run_generation(request, tmp_path).completed == 1
    archive = next(tmp_path.glob("groups/**/*.zip"))
    saved = next(g.load_group(archive))
    assert g.explain_requested_task(request, saved, [0])["kind"] == "observation_sequence"
    result = network_graph(
        {"archive": str(archive), "task_id": 0, "episode_id": saved.episode_id, "indices": [0]}
    )
    assert result["graph"]["kind"] == "observation_sequence"
    record = json.loads(saved.recipe_json)
    record["outer_selection"]["ticket"] = -1
    with pytest.raises(ValueError, match="replay|binding"):
        g.explain_requested_task(request, replace(saved, recipe_json=json.dumps(record)), [0])
