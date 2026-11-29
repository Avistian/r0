"""Actual normalized roots, source geometry, frozen backend custody and transport."""

import importlib
import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, TypedDict, cast

import numpy as np
import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.priors.lib.generator_snapshot import snapshot_generator
from r0.modules.priors.lib.linear import LinearRecipe
from r0.modules.priors.lib.tabicl_conversion_options import TabICLConversionOptions
from r0.modules.priors.lib.tabicl_group_prior import (
    sample_tabicl_group_prior,
    sample_tabicl_subgroup,
)
from r0.modules.priors.lib.tabicl_subgroup_tree import (
    TabICLSubgroupTree,
    sample_tabicl_subgroup_tree,
)
from r0.modules.priors.lib.tabicl_subgroup_tree_helpers import tree_blueprint
from r0.modules.priors.lib.tabicl_subgroup_tree_output import (
    tabicl_subgroup_tree_from_dict,
)
from r0.modules.priors.lib.xgboost_vector import evaluate_xgboost_vector


class Streams(TypedDict):
    architecture_rng: np.random.Generator
    root_model_rng: np.random.Generator
    root_selection_rng: np.random.Generator
    population_rng: np.random.Generator
    parameter_rng: np.random.Generator
    target_rng: np.random.Generator
    backend_rng: np.random.Generator
    conversion_rng: np.random.Generator


def streams() -> Streams:
    return Streams(
        architecture_rng=np.random.default_rng(1),
        root_model_rng=np.random.default_rng(2),
        root_selection_rng=np.random.default_rng(11),
        population_rng=np.random.default_rng(4),
        parameter_rng=np.random.default_rng(5),
        target_rng=np.random.default_rng(6),
        backend_rng=np.random.default_rng(7),
        conversion_rng=np.random.default_rng(8),
    )


@pytest.fixture(scope="module", params=[0, 2, 5])
def sampled(request: pytest.FixtureRequest):
    group = sample_tabicl_group_prior(0, rng=np.random.default_rng(0), is_causal=True)
    subgroup = sample_tabicl_subgroup(
        group, 0, rng=np.random.default_rng(1), mechanism_policy="tree"
    )
    task = LinearRecipe(rows=16, context_rows=8, features=4, signal_features=4, active_features=4)
    options = TabICLConversionOptions(6, request.param, str(group.switch("multiclass_type")))
    return sample_tabicl_subgroup_tree(subgroup, task, options, seed=33, task_id=0, **streams())


def test_source_roots_and_fit_inputs_independent_oracle(sampled: TabICLSubgroupTree):
    columns: list[np.ndarray[Any, np.dtype[np.float64]]] = []
    for coordinate, raw in zip(sampled.roots.law.coordinates, sampled.root_raw, strict=True):
        x = np.asarray(raw.values, dtype=np.float64)
        if coordinate.family == "gaussian":
            x = coordinate.location + coordinate.scale * x
        elif coordinate.family == "zipf":
            assert coordinate.clip == 10
            x = np.minimum(x, 10)
            x = x - x.mean()
        elif coordinate.family == "categorical":
            x = (x - x.mean()) / x.std(ddof=1)
        columns.append(x)
    expected = np.column_stack(columns)
    assert sampled.batch.modes == ("center", "standardize", "identity", "center")
    np.testing.assert_array_equal(sampled.values, expected)
    np.testing.assert_array_equal(sampled.fits[0].inputs, expected)
    first_output = evaluate_xgboost_vector(sampled.fits[0].function, expected).astype(np.float64)
    np.testing.assert_array_equal(sampled.fits[1].inputs, first_output)
    assert sampled.base.nodes[1].noise_scale == (0.0,) * 6
    assert len(sampled.fits) == 2
    assert sampled.base.nodes[-1].function.output_width == 1
    assert sampled.subgroup.group.is_causal  # Source tree explicitly overrides this switch.
    assert sampled.roots.profile.presample_gaussian
    assert sampled.roots.profile.selector == "tabicl-code-mixed"


def test_archive_generation_and_inspection_never_refit(
    sampled: TabICLSubgroupTree, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    original_import = importlib.import_module

    def no_backend(name: str, *args: Any, **kwargs: Any):
        if name == "xgboost":
            raise AssertionError("archive validation must not import/refit backend")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(importlib, "import_module", no_backend)
    payload = json.loads(json.dumps(asdict(sampled)))
    decoded = p.recipe_from_dict(payload)
    assert decoded == sampled
    task = p.generate_task(decoded, seed=33, task_id=0)
    assert task.inputs.shape == (16, 6)
    assert task.scores.shape == (16, 1)
    assert task.targets.dtype == (torch.float64 if sampled.task.classes == 0 else torch.int64)
    path = tmp_path / "tree.zip"
    g.save_group(path, [(0, task)], max_bytes=32_000_000)
    saved = next(g.load_group(path))
    assert saved.recipe_json == task.recipe_json
    assert torch.equal(saved.inputs, task.inputs)
    result = p.explain_generation(saved, [15, 0, 15])
    assert result["signal_max_error"] == result["target_max_error"] == 0
    changed = saved.targets + 1
    if sampled.task.classes:
        changed %= sampled.task.classes
    with pytest.raises(ValueError, match="tensors"):
        p.explain_generation(replace(saved, targets=changed), [0])
    with pytest.raises(ValueError, match="identity"):
        p.generate_task(decoded, seed=34, task_id=0)


def test_archive_tampering_rejected(sampled: TabICLSubgroupTree):
    for name in ("root", "fit-input", "raw", "architecture", "stream", "conversion", "version"):
        payload = json.loads(json.dumps(asdict(sampled)))
        if name == "root":
            payload["values"][0][0] += 1
        elif name == "fit-input":
            payload["fits"][0]["inputs"][0][0] += 1
        elif name == "raw":
            payload["root_raw"][0]["values"][0] += 1
        elif name == "architecture":
            payload["base"]["nodes"][1]["noise_scale"][0] = 0.2
        elif name == "stream":
            payload["final"][0] = payload["initial"][0]
        elif name == "conversion":
            payload["conversion"]["targets"][0] += 1
        else:
            payload["version"] = "unknown"
        with pytest.raises(ValueError, match="differ|invalid"):
            tabicl_subgroup_tree_from_dict(payload)


@pytest.mark.parametrize("engine", ["PCG64", "PCG64DXSM", "Philox", "SFC64", "MT19937"])
def test_per_table_architecture_and_noise_oracle(sampled: TabICLSubgroupTree, engine: str):
    factory = getattr(np.random, engine)
    active = np.random.Generator(factory(33))
    oracle = np.random.Generator(factory(33))
    layers, width = int(oracle.integers(1, 3)), int(oracle.integers(3, 10))
    widths = (width,) * layers + (1,)
    expected = [(0.0,) * widths[0]]
    for w in widths[1:]:
        expected.append(tuple(np.abs(oracle.normal(0, sampled.subgroup.value("noise_std"), w))))
    base, _ = tree_blueprint(
        sampled.subgroup,
        sampled.base.task,
        sampled.roots,
        active,
        sampled.limits,
        sampled.subgroup.group.raw_limits,
    )
    assert tuple(n.function.output_width for n in base.nodes[1:]) == widths
    assert [n.noise_scale for n in base.nodes[1:]] == expected
    assert snapshot_generator(active) == snapshot_generator(oracle)


def test_backend_failure_rolls_back_every_stream(
    sampled: TabICLSubgroupTree, monkeypatch: pytest.MonkeyPatch
):
    import r0.modules.priors.lib.tabicl_subgroup_tree as module

    rngs = streams()
    before = {
        key: snapshot_generator(value)
        for key, value in cast(dict[str, np.random.Generator], rngs).items()
    }

    def fail(*args: Any, **kwargs: Any):
        raise RuntimeError("backend failure")

    monkeypatch.setattr(module, "fit_population_xgboost", fail)
    with pytest.raises(RuntimeError, match="backend failure"):
        sample_tabicl_subgroup_tree(
            sampled.subgroup,
            sampled.base.task,
            sampled.conversion.options,
            seed=33,
            task_id=0,
            **rngs,
        )
    assert before == {
        key: snapshot_generator(value)
        for key, value in cast(dict[str, np.random.Generator], rngs).items()
    }


def test_normalized_context_budget_rejects_before_backend(
    sampled: TabICLSubgroupTree, monkeypatch: pytest.MonkeyPatch
):
    import r0.modules.priors.lib.tabicl_subgroup_tree as module
    from r0.modules.priors.lib.causal_limits import CausalLimits

    def fail(*args: Any, **kwargs: Any):
        raise AssertionError("resource admission must precede fitting")

    monkeypatch.setattr(module, "fit_population_xgboost", fail)
    options = replace(sampled.conversion.options, limits=CausalLimits(parameters=50_000))
    rngs = streams()
    before = {
        key: snapshot_generator(value)
        for key, value in cast(dict[str, np.random.Generator], rngs).items()
    }
    with pytest.raises(ValueError, match="limit|aggregate"):
        sample_tabicl_subgroup_tree(
            sampled.subgroup, sampled.base.task, options, seed=33, task_id=0, **rngs
        )
    assert before == {
        key: snapshot_generator(value)
        for key, value in cast(dict[str, np.random.Generator], rngs).items()
    }


def test_later_tree_fits_include_upstream_innovations(sampled: TabICLSubgroupTree):
    from r0.modules.priors.lib.functional_causal_evaluation import functional_rng

    rngs = streams()
    rngs["architecture_rng"] = np.random.default_rng(0)
    deeper = sample_tabicl_subgroup_tree(
        sampled.subgroup, sampled.base.task, sampled.conversion.options, seed=33, task_id=0, **rngs
    )
    assert len(deeper.fits) == 3
    inputs = np.asarray(deeper.values)
    for index, fit in enumerate(deeper.fits, 1):
        np.testing.assert_array_equal(fit.inputs, inputs)
        output = evaluate_xgboost_vector(fit.function, inputs).astype(np.float64)
        noise = np.column_stack(
            [
                functional_rng(33, 0, "innovation", index, j).normal(size=16)
                for j in range(output.shape[1])
            ]
        )
        inputs = output + noise * np.asarray(deeper.base.nodes[index].noise_scale)
