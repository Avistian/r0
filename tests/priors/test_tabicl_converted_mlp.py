"""Converted source tasks retain source and label-conversion custody in archives."""

import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.priors.lib.generator_snapshot import snapshot_generator


@pytest.fixture(scope="module")
def source():
    group = p.sample_tabicl_group_prior(0, rng=np.random.default_rng(41))
    subgroup = p.sample_tabicl_subgroup(group, 1, rng=np.random.default_rng(1))
    return p.sample_tabicl_scalar_mlp(
        subgroup,
        p.LinearRecipe(rows=16, context_rows=8, features=2, signal_features=2, active_features=2),
        seed=33,
        task_id=42,
        named_rng=np.random.default_rng(100),
        weight_rng=np.random.default_rng(101),
        noise_rng=np.random.default_rng(102),
        root_model_rng=np.random.default_rng(103),
        root_selection_rng=np.random.default_rng(104),
        population_rng=np.random.default_rng(105),
        activation_rng=np.random.default_rng(106),
    )


@pytest.mark.parametrize("classes", [0, 2, 5])
def test_converted_task_archive_episode_and_inspection(
    source: p.TabICLScalarMLP, classes: int, tmp_path: Path
):
    options = p.TabICLConversionOptions(
        4, classes, str(source.subgroup.group.switch("multiclass_type")), cat_prob=1
    )
    recipe = p.convert_tabicl_scalar_mlp(source, options, rng=np.random.default_rng(0))
    restored = p.recipe_from_dict(json.loads(json.dumps(asdict(recipe))))
    assert restored == recipe
    task = p.generate_task(restored, seed=33, task_id=42)
    assert task.inputs.shape == (16, 4)
    assert task.scores.shape == (16, 1)
    assert task.probabilities is None
    assert task.target_origin == "native-variable-v1"
    assert len(task.classes) == classes
    assert task.targets.dtype == (torch.int64 if classes else torch.float64)
    torch.testing.assert_close(
        task.inputs, torch.tensor(recipe.conversion.features, dtype=torch.float64)
    )
    torch.testing.assert_close(
        task.targets, torch.tensor(recipe.conversion.targets, dtype=task.targets.dtype)
    )
    task.episode()
    path = tmp_path / "converted.zip"
    g.save_group(path, [(42, task)], max_bytes=32 * 1024**2)
    saved = next(g.load_group(path))
    assert saved.recipe_json == task.recipe_json
    trace = p.explain_generation(saved, [15, 0, 15])
    assert trace["signal_max_error"] < 1e-12
    assert trace["target_max_error"] < 1e-12
    assert trace["episode_id"] == saved.episode_id
    ids = [node["id"] for node in trace["nodes"]]
    assert len(ids) == len(set(ids))
    with pytest.raises(ValueError, match="tensors"):
        p.explain_generation(replace(saved, inputs=saved.inputs + 0.1), [0])
    if classes:
        with pytest.raises(ValueError, match="tensors"):
            p.explain_generation(replace(saved, targets=(saved.targets + 1) % classes), [0])
    else:
        with pytest.raises(ValueError, match="tensors"):
            p.explain_generation(replace(saved, targets=saved.targets + 1), [0])
    with pytest.raises(ValueError, match="identity"):
        p.generate_task(recipe, seed=33, task_id=43)


def test_group_conversion_mode_mismatch_rolls_back(source: p.TabICLScalarMLP):
    mode = "value" if source.subgroup.group.switch("multiclass_type") == "rank" else "rank"
    rng = np.random.default_rng(5)
    before = snapshot_generator(rng)
    with pytest.raises(ValueError, match="group controls"):
        p.convert_tabicl_scalar_mlp(source, p.TabICLConversionOptions(2, 5, mode), rng=rng)
    assert snapshot_generator(rng) == before


@pytest.mark.parametrize(("features", "classes"), [(257, 5), (4, 101)])
def test_carrier_limits_reject_without_clipping_or_rng_change(
    source: p.TabICLScalarMLP, features: int, classes: int
):
    rng = np.random.default_rng(0)
    before = snapshot_generator(rng)
    options = p.TabICLConversionOptions(
        features, classes, str(source.subgroup.group.switch("multiclass_type")), cat_prob=0
    )
    with pytest.raises(ValueError, match="sizes|class"):
        p.convert_tabicl_scalar_mlp(source, options, rng=rng)
    assert snapshot_generator(rng) == before
