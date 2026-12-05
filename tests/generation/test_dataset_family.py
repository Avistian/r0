"""Families compose existing samplers and replay across varying dataset shapes."""

import json
from dataclasses import asdict
from pathlib import Path

import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.episodes import TaskType
from r0.modules.generation.lib.requests import generate_requested, record_matches


def test_family_shape_sampling_replay_and_online():
    request = g.dataset_family_request(
        task=p.LinearRecipe(),
        shape=p.TabICLShapeOptions(
            min_features=2,
            max_features=6,
            min_seq_len=16,
            max_seq_len=33,
            min_train_size=0.5,
            max_train_size=0.5,
        ),
        mechanism={"sampling": {"family": "linear", "profile": "broad-v1"}},
        seed=17,
        count=8,
    )
    assert g.request_from_dict(json.loads(json.dumps(asdict(request)))) == request
    tasks = [generate_requested(request, i) for i in range(8)]
    assert len({tuple(t.inputs.shape) for t in tasks}) > 1
    assert len({t.mechanism_json for t in tasks}) > 1
    with g.OnlineDatasetStream(request, workers=2) as stream:
        for expected, item in zip(tasks, stream, strict=True):
            assert torch.equal(expected.inputs, item.task.inputs)
            assert expected.recipe_json == item.task.recipe_json
            record = json.loads(item.task.recipe_json)
            assert record_matches(record, request, item.task_id)
            record["family_sampling"]["shape"]["subgroup"]["features"] += 1
            assert not record_matches(record, request, item.task_id)
            stream.acknowledge(item.task_id)


def test_family_rejects_unknown_binding():
    with pytest.raises(ValueError, match="binding"):
        g.dataset_family_request(
            task=p.LinearRecipe(),
            shape=p.TabICLShapeOptions(),
            mechanism={"sampling": {"$dimension": "unknown"}},
            seed=0,
            count=1,
        )


@pytest.mark.parametrize("component", ["graph/lin", "network/dense", "tree/soft", "tree/ensemble"])
@pytest.mark.parametrize(
    ("task_type", "classes"), [("regression", 0), ("binary", 2), ("multiclass", 3)]
)
def test_composed_mechanisms_bind_dimensions_and_targets(
    component: str, task_type: TaskType, classes: int
):
    request = g.dataset_family_request(
        task=p.LinearRecipe(task_type=task_type, classes=classes),
        shape=p.TabICLShapeOptions(
            min_features=3, max_features=3, max_seq_len=16, min_train_size=0.5, max_train_size=0.5
        ),
        mechanism=g.dataset_family_components()[component]["mechanism"],
        seed=2,
        count=1,
    )
    task = generate_requested(request, 0)
    assert tuple(task.inputs.shape) == (16, 3)
    assert task.task_type == task_type
    assert record_matches(json.loads(task.recipe_json), request, 0)
    assert p.explain_generation(task, [0])["nodes"]


def test_family_saved_roundtrip(tmp_path: Path):
    request = g.dataset_family_request(
        task=p.LinearRecipe(),
        shape=p.TabICLShapeOptions(
            min_features=2, max_features=4, max_seq_len=16, min_train_size=0.5, max_train_size=0.5
        ),
        mechanism={"sampling": {"family": "linear"}},
        seed=7,
        count=2,
    )
    g.run_generation(request, tmp_path / "run")
    archives = sorted((tmp_path / "run").glob("groups/**/*.zip"))
    assert len(archives) == 2
    for i, archive in enumerate(archives):
        task = next(g.load_group(archive))
        assert record_matches(json.loads(task.recipe_json), request, i)
        assert torch.equal(task.inputs, generate_requested(request, i).inputs)


def test_family_record_replay_retains_distribution():
    request = g.dataset_family_request(
        task=p.LinearRecipe(),
        shape=p.TabICLShapeOptions(
            min_features=2, max_features=4, max_seq_len=16, min_train_size=0.5, max_train_size=0.5
        ),
        mechanism={"sampling": {"family": "linear"}},
        seed=7,
        count=2,
    )
    task = generate_requested(request, 1)
    replay = g.dataset_family_from_record(json.loads(task.recipe_json))
    assert generate_requested(replay, 1).recipe_json == task.recipe_json
    assert torch.equal(generate_requested(replay, 1).inputs, task.inputs)


def test_existing_construction_is_parametrized_without_changing_its_priors():
    from r0.modules.explorer.lib.construction import construction_examples

    controls = construction_examples()["Explicit causal graph"]
    mechanism = g.construction_family_mechanism(controls)
    assert mechanism is not None
    assert mechanism["construction"]["controls"]["source"]["function_prior"] == json.loads(
        json.dumps(controls["function_prior"])
    )
    request = g.dataset_family_request(
        task=p.LinearRecipe(task_type="multiclass", classes=4),
        shape=p.TabICLShapeOptions(
            min_features=5, max_features=5, max_seq_len=16, min_train_size=0.5, max_train_size=0.5
        ),
        mechanism=mechanism,
        seed=3,
        count=2,
    )
    first, second = (generate_requested(request, i) for i in (0, 1))
    assert first.inputs.shape == (16, 5)
    assert len(first.classes) == 4
    assert first.mechanism_json != second.mechanism_json


def test_family_combines_observation_priors_and_outer_mixture(tmp_path: Path):
    observation = g.ObservationRequest(p.MissingnessPlan("mcar", (0,), probability=0.2))
    family = g.dataset_family_request(
        task=p.LinearRecipe(),
        shape=p.TabICLShapeOptions(
            min_features=2, max_features=4, max_seq_len=16, min_train_size=0.5, max_train_size=0.5
        ),
        mechanism={"sampling": {"family": "linear"}, "observation": asdict(observation)},
        seed=9,
        count=1,
    )
    mixture = g.categorical_source_request((("observed-family", 1, family),), seed=9, count=1)
    task = generate_requested(mixture, 0)
    assert task.missing_mask is not None
    assert record_matches(json.loads(task.recipe_json), mixture, 0)
    g.run_generation(mixture, tmp_path / "mixture")
    saved = next(g.load_group(next((tmp_path / "mixture").glob("groups/**/*.zip"))))
    assert saved.recipe_json == task.recipe_json


@pytest.mark.parametrize(
    "component",
    ["graph/parents-tabiclv2", "graph/parents-mitra2", "graph/pipeline", "graph/source-i2"],
)
def test_source_composition_interfaces(component: str):
    mechanism = g.dataset_family_components()[component]["mechanism"]
    if component == "graph/source-i2":
        # Explicit test envelope, preserving the node-count law rather than retrying a draw.
        source = mechanism["construction"]["controls"]["request"]
        source["proposals"]["max_nodes"] = 4
        source["geometry"]["topology"]["nodes"] = 4
        source["geometry"]["function_prior"]["functions"] = "lin"
        source["geometry"]["root_prior"]["function"]["functions"] = "lin"
    request = g.dataset_family_request(
        task=p.LinearRecipe(),
        shape=p.TabICLShapeOptions(
            min_features=2, max_features=2, max_seq_len=16, min_train_size=0.5, max_train_size=0.5
        ),
        mechanism=mechanism,
        seed=2,
        count=1,
    )
    task = generate_requested(request, 0)
    assert task.inputs.shape == (16, 2)
    assert record_matches(json.loads(task.recipe_json), request, 0)


def test_typed_converter_family_keeps_categories_and_varies_width():
    from r0.modules.explorer.lib.converted import converted_examples

    controls = converted_examples()["Typed categorical converter pipelines"]
    mechanism = g.construction_family_mechanism(controls)
    assert mechanism is not None
    request = g.dataset_family_request(
        task=p.LinearRecipe(task_type="binary", classes=2),
        shape=p.TabICLShapeOptions(
            min_features=4, max_features=4, max_seq_len=16, min_train_size=0.5, max_train_size=0.5
        ),
        mechanism=mechanism,
        seed=3,
        count=1,
    )
    task = generate_requested(request, 0)
    assert task.inputs.shape == (16, 4)
    assert len(task.classes) == 2
    assert any(feature.vocabulary for feature in task.feature_schema)
    assert record_matches(json.loads(task.recipe_json), request, 0)


@pytest.mark.parametrize(
    "name",
    [
        "Source root: p1-code-mixed / standard Gaussian parameters / dense",
        "Prototype root: dense / dirichlet-concentration-r0 / ceil-r0",
        "Noisy Source root: p1-code-mixed / standard Gaussian parameters / dense",
    ],
)
def test_root_prototype_and_noise_components_combine_in_families(name: str):
    from r0.modules.explorer.lib.construction import construction_examples

    mechanism = g.construction_family_mechanism(construction_examples()[name])
    assert mechanism is not None
    request = g.dataset_family_request(
        task=p.LinearRecipe(task_type="multiclass", classes=3),
        shape=p.TabICLShapeOptions(
            min_features=3, max_features=3, max_seq_len=16, min_train_size=0.5, max_train_size=0.5
        ),
        mechanism=mechanism,
        seed=3,
        count=2,
    )
    first, second = (generate_requested(request, i) for i in (0, 1))
    assert first.inputs.shape == (16, 3)
    assert len(first.classes) == 3
    assert first.mechanism_json != second.mechanism_json
    assert record_matches(json.loads(first.recipe_json), request, 0)


@pytest.mark.parametrize("component", ["fitted-tree/dt", "tree/direct-forest"])
@pytest.mark.parametrize(("task_type", "classes"), [("regression", 0), ("multiclass", 3)])
def test_fitted_and_direct_forest_families(component: str, task_type: TaskType, classes: int):
    request = g.dataset_family_request(
        task=p.LinearRecipe(task_type=task_type, classes=classes),
        shape=p.TabICLShapeOptions(
            min_features=3, max_features=3, max_seq_len=16, min_train_size=0.5, max_train_size=0.5
        ),
        mechanism=g.dataset_family_components()[component]["mechanism"],
        seed=3,
        count=1,
    )
    task = generate_requested(request, 0)
    assert task.inputs.shape == (16, 3)
    assert task.task_type == task_type
    assert record_matches(json.loads(task.recipe_json), request, 0)
    assert g.explain_requested_task(request, task, [0])["nodes"]
