"""Latent causal MLP transport, conversion, replay and rejection at public boundaries."""

import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import TypedDict, cast

import numpy as np
import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.priors.lib.generator_snapshot import snapshot_generator
from r0.modules.priors.lib.tabicl_causal_mlp import TabICLCausalMLP, sample_tabicl_causal_mlp


class Streams(TypedDict):
    named_rng: np.random.Generator
    weight_rng: np.random.Generator
    noise_rng: np.random.Generator
    root_model_rng: np.random.Generator
    root_selection_rng: np.random.Generator
    population_rng: np.random.Generator
    activation_rng: np.random.Generator
    readout_rng: np.random.Generator
    conversion_rng: np.random.Generator


def streams() -> Streams:
    return Streams(
        named_rng=np.random.default_rng(1),
        weight_rng=np.random.default_rng(2),
        noise_rng=np.random.default_rng(3),
        root_model_rng=np.random.default_rng(4),
        root_selection_rng=np.random.default_rng(5),
        population_rng=np.random.default_rng(6),
        activation_rng=np.random.default_rng(7),
        readout_rng=np.random.default_rng(8),
        conversion_rng=np.random.default_rng(9),
    )


def controls(classes: int):
    group = p.sample_tabicl_group_prior(0, rng=np.random.default_rng(0), is_causal=True)
    subgroup = p.sample_tabicl_subgroup(
        group, 0, rng=np.random.default_rng(1), mechanism_policy="mlp"
    )
    task = p.LinearRecipe(rows=16, context_rows=8, features=2, signal_features=2, active_features=2)
    options = p.TabICLConversionOptions(4, classes, str(group.switch("multiclass_type")))
    return subgroup, task, options


@pytest.fixture(scope="module", params=[0, 2, 5])
def recipe(request: pytest.FixtureRequest):
    return sample_tabicl_causal_mlp(*controls(request.param), seed=33, task_id=0, **streams())


def test_causal_public_archive_and_readouts(recipe: TabICLCausalMLP, tmp_path: Path):
    decoded = p.recipe_from_dict(json.loads(json.dumps(asdict(recipe))))
    assert decoded == recipe
    realization = recipe.realization
    assert realization.network.function.input_width == 4  # Distinct from observed width two.
    assert len(realization.network.function.blocks) == 5
    assert realization.network.function.output_width == 20  # No synthetic scalar output layer.
    assert realization.readout.pool_width == 80
    assert realization.noise.stages[0] is None
    assert len(realization.noise.stages) == 5
    task = p.generate_task(decoded, seed=33, task_id=0)
    assert task.inputs.shape == (16, 4)
    assert task.scores.shape == (16, 1)
    assert len(task.classes) == recipe.options.classes
    assert task.targets.dtype == (torch.int64 if recipe.options.classes else torch.float64)
    torch.testing.assert_close(
        task.inputs, torch.tensor(realization.conversion.features, dtype=torch.float64)
    )
    task.episode()
    path = tmp_path / "causal.zip"
    g.save_group(path, [(0, task)], max_bytes=32_000_000)
    saved = next(g.load_group(path))
    assert saved.recipe_json == task.recipe_json
    trace = p.explain_generation(saved, [15, 0, 15])
    assert trace["signal_max_error"] < 1e-12
    assert trace["target_max_error"] < 1e-12
    assert trace["episode_id"] == saved.episode_id
    ids = [n["id"] for n in trace["nodes"]]
    assert len(ids) == len(set(ids))
    with pytest.raises(ValueError, match="tensors"):
        p.explain_generation(replace(saved, inputs=saved.inputs + 0.1), [0])
    with pytest.raises(ValueError, match="identity"):
        p.generate_task(decoded, seed=34, task_id=0)


def test_archive_causal_provenance_tampering(recipe: TabICLCausalMLP):
    for path in ("readout", "values", "stream", "classes"):
        payload = json.loads(json.dumps(asdict(recipe)))
        if path == "readout":
            payload["realization"]["readout"]["features"].reverse()
        elif path == "values":
            payload["realization"]["values"][0][0] += 1
        elif path == "stream":
            payload["final"][7] = payload["initial"][7]
        else:
            payload["realization"]["conversion"]["targets"][0] += 1
        with pytest.raises(ValueError, match="differs"):
            p.recipe_from_dict(payload)


def test_all_streams_rollback_after_late_conversion_rejection():
    subgroup, task, options = controls(5)
    options = replace(options, category_limit=2, cat_prob=1)
    owned = streams()
    before = tuple(snapshot_generator(cast(np.random.Generator, r)) for r in owned.values())
    with pytest.raises(ValueError, match="categor"):
        sample_tabicl_causal_mlp(subgroup, task, options, seed=33, task_id=0, **owned)
    assert tuple(snapshot_generator(cast(np.random.Generator, r)) for r in owned.values()) == before


def test_frozen_source_mutation_rejected(recipe: TabICLCausalMLP):
    source = recipe.realization
    original = source.values
    object.__setattr__(source, "values", ((original[0][0] + 1, *original[0][1:]), *original[1:]))
    try:
        with pytest.raises(ValueError, match="differs"):
            recipe.validate_custody()
    finally:
        object.__setattr__(source, "values", original)


def test_mutated_conversion_controls_rejected(recipe: TabICLCausalMLP):
    original = recipe.options.version
    object.__setattr__(recipe.options, "version", "unknown")
    try:
        with pytest.raises(ValueError, match="conversion options"):
            recipe.validate_custody()
    finally:
        object.__setattr__(recipe.options, "version", original)
