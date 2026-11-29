"""Proposal envelope integration checks use retained mechanisms, not fresh fits."""

import copy
import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from r0.modules import priors as p
from r0.modules.priors.lib.cauchy_graph import CauchyGraphPrior
from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.generator_snapshot import snapshot_generator
from r0.modules.priors.lib.geometry_graph_request import GeometryGraphRequest
from r0.modules.priors.lib.i2_geometry import I2GeometryRequest, sample_i2_geometry
from r0.modules.priors.lib.i2_geometry_output import generate_i2_geometry, i2_geometry_from_dict
from r0.modules.priors.lib.i2_graph_proposals import I2GraphProposalRequest
from r0.modules.priors.lib.joint_function_prior import JointFunctionPrior
from r0.modules.priors.lib.joint_observation_plans import FeatureGroup
from r0.modules.priors.lib.joint_root_plans import JointRootPrior
from r0.modules.priors.lib.joint_width_plans import JointWidthPrior
from r0.modules.priors.lib.linear import LinearRecipe


def request(*, offset: float = -1e100, cap: int = 3, family: str = "lin"):
    proposals = I2GraphProposalRequest(
        min_nodes=2,
        max_nodes=2,
        groups=(FeatureGroup("x", 1), FeatureGroup("y", 1)),
        subsample=False,
        offset=offset,
        filter_unpredictable_graphs=True,
        proposal_limit=cap,
    )
    function = JointFunctionPrior(functions=family)
    geometry = GeometryGraphRequest(
        CauchyGraphPrior(2, offset),
        LinearRecipe(rows=16, context_rows=8, features=1, signal_features=1, active_features=1),
        subsample=False,
        width_prior=JointWidthPrior(1, 2),
        calibration_rows=4,
        root_prior=JointRootPrior(families=("gaussian",), function=function),
        function_prior=function,
    )
    return I2GeometryRequest(proposals, geometry)


def sample(controls: I2GeometryRequest, engine: str = "PCG64", named_seed: int = 8):
    rngs = [np.random.Generator(getattr(np.random, engine)(seed)) for seed in (named_seed, 2, 5, 6)]
    return sample_i2_geometry(
        controls, named_rng=rngs[0], raw_rng=rngs[1], calibration_rng=rngs[2], fit_rng=rngs[3]
    )


@pytest.mark.parametrize("engine", ["PCG64", "PCG64DXSM", "MT19937", "Philox", "SFC64"])
def test_roundtrip_all_engines_and_no_refit(engine: str, monkeypatch: pytest.MonkeyPatch):
    recipe = sample(request(offset=1e100), engine)
    assert recipe.accepted
    before = p.generate_task(recipe, seed=19, task_id=23)
    import r0.modules.priors.lib.geometry_graph_sampling as geometry
    import r0.modules.priors.lib.joint_graph_materialization as materialization

    def forbidden(*args: object, **kwargs: object):
        raise AssertionError("mechanism refit forbidden")

    monkeypatch.setattr(geometry, "materialize_joint_graph", forbidden)
    monkeypatch.setattr(materialization, "materialize_joint_graph", forbidden)
    restored = p.recipe_from_dict(json.loads(json.dumps(asdict(recipe))))
    after = p.generate_task(restored, seed=19, task_id=23)
    assert before.recipe_json == after.recipe_json
    assert torch.equal(before.inputs, after.inputs)
    assert torch.equal(before.targets, after.targets)
    assert restored == recipe


def test_rejected_prefix_and_explicit_exhaustion():
    accepted = sample(request())
    assert len(accepted.proposals.proposals) == 2
    assert accepted.graph is not None
    prefix = accepted.proposals.registry
    assert accepted.graph.registry.operations[: len(prefix.operations)] == prefix.operations
    exhausted = sample(request(cap=1))
    assert exhausted.exhausted
    assert exhausted.graph is None
    assert exhausted.final[2:] == exhausted.initial[2:]
    assert i2_geometry_from_dict(json.loads(json.dumps(asdict(exhausted)))) == exhausted
    with pytest.raises(ValueError, match="exhausted"):
        generate_i2_geometry(exhausted, seed=0, task_id=0)


def test_metadata_and_runtime_tampering():
    recipe = sample(request(offset=1e100))
    data = json.loads(json.dumps(asdict(recipe)))
    for path, value in [
        (("version",), "unknown"),
        (("proposals", "proposals", 0, "reason"), "disabled"),
        (("graph", "raw", 0, "values", 0), 123.0),
        (("graph", "runtime", "version"), "unknown"),
    ]:
        broken = copy.deepcopy(data)
        cursor = broken
        for key in path[:-1]:
            cursor = cursor[key]
        cursor[path[-1]] = value
        with pytest.raises(ValueError, match="unknown|differs|unsupported|replay|version"):
            i2_geometry_from_dict(broken)
    with pytest.raises(ValueError, match="limit|budget"):
        i2_geometry_from_dict(data, limits=CausalLimits(parameters=1))


def test_prefit_budget_rejection_rolls_back(monkeypatch: pytest.MonkeyPatch):
    controls = request()
    cap = CausalLimits(parameters=500)
    controls = replace(
        controls,
        proposals=replace(controls.proposals, limits=cap),
        geometry=replace(controls.geometry, limits=cap),
    )
    rngs = [np.random.default_rng(s) for s in (8, 2, 5, 6)]
    initial = tuple(snapshot_generator(r) for r in rngs)
    import r0.modules.priors.lib.i2_geometry as module

    def forbidden(*args: object, **kwargs: object):
        raise AssertionError("fit before budget admission")

    monkeypatch.setattr(module, "materialize_geometry_tail", forbidden)
    with pytest.raises(ValueError, match="limit|budget"):
        sample_i2_geometry(
            controls, named_rng=rngs[0], raw_rng=rngs[1], calibration_rng=rngs[2], fit_rng=rngs[3]
        )
    assert tuple(snapshot_generator(r) for r in rngs) == initial


@pytest.mark.parametrize("family", ["tree", "disc", "em", "mlp", "gp", "quad", "prod"])
def test_fitted_and_composite_family_archives(family: str):
    recipe = sample(request(offset=1e100, family=family), named_seed=0 if family == "mlp" else 8)
    assert recipe.graph is not None
    restored = i2_geometry_from_dict(json.loads(json.dumps(asdict(recipe))))
    assert restored == recipe


@pytest.mark.parametrize("family", ["uniform", "ball", "covariance"])
def test_root_population_raw_binding(family: str):
    controls = request(offset=1e100)
    controls = replace(
        controls,
        geometry=replace(
            controls.geometry, root_prior=replace(controls.geometry.root_prior, families=(family,))
        ),
    )
    recipe = sample(controls)
    assert i2_geometry_from_dict(json.loads(json.dumps(asdict(recipe)))) == recipe


def test_coherent_tree_equation_tamper_rejected_by_raw_binding():
    recipe = sample(request(offset=1e100, family="tree"))
    data = json.loads(json.dumps(asdict(recipe)))
    tree = data["graph"]["realizations"][1]
    tree["leaf_gaussian"][0][0][0] += 1
    tree["function"]["leaves"][0][0][0] += 1
    data["graph"]["runtime"]["nodes"][1]["function"]["leaves"][0][0][0] += 1
    with pytest.raises(ValueError, match="raw draw"):
        i2_geometry_from_dict(data)


@pytest.mark.parametrize("task_type", ["regression", "binary", "multiclass"])
def test_saved_table_inspection_and_mutation(tmp_path: Path, task_type: str):
    from r0.modules import generation as g

    controls = request(offset=1e100, family="tree")
    classes = {"regression": 0, "binary": 2, "multiclass": 3}[task_type]
    task_control = replace(controls.geometry.task, task_type=task_type, classes=classes)
    controls = replace(
        controls,
        geometry=replace(controls.geometry, task=task_control),
        proposals=replace(
            controls.proposals,
            groups=(FeatureGroup("x", 1), FeatureGroup("y", 3 if task_type == "multiclass" else 1)),
        ),
    )
    recipe = sample(controls)
    task = p.generate_task(recipe, seed=19, task_id=23)
    path = tmp_path / "i2.zip"
    g.save_group(path, [(23, task)], max_bytes=32_000_000)
    saved = next(g.load_group(path))
    assert saved.recipe_json == task.recipe_json
    result = p.explain_generation(saved, [15, 0, 15])
    assert result["signal_max_error"] == result["target_max_error"] == 0
    with pytest.raises(ValueError, match="tensors differ"):
        p.explain_generation(replace(saved, inputs=saved.inputs + 1), [0])


def test_source_numerical_failure_rolls_back_all_streams():
    from r0.modules.priors.lib.generation_errors import NumericalGenerationError

    rngs = [np.random.default_rng(s) for s in (8, 2, 5, 6)]
    initial = tuple(snapshot_generator(r) for r in rngs)
    with pytest.raises(NumericalGenerationError, match="nonfinite relu_power"):
        sample_i2_geometry(
            request(offset=1e100, family="mlp"),
            named_rng=rngs[0],
            raw_rng=rngs[1],
            calibration_rng=rngs[2],
            fit_rng=rngs[3],
        )
    assert tuple(snapshot_generator(r) for r in rngs) == initial


def test_fit_population_bound_to_evaluated_ancestors(monkeypatch: pytest.MonkeyPatch):
    import r0.modules.priors.lib.i2_materialized_decoding as decoder

    recipe = sample(request(offset=1e100, family="tree"))
    original = decoder.sample_functional_prefix

    def shifted(*args: Any, **kwargs: Any):
        result = original(*args, **kwargs)
        return replace(result, states=tuple(value + 1 for value in result.states))

    monkeypatch.setattr(decoder, "sample_functional_prefix", shifted)
    with pytest.raises(ValueError, match="fit inputs differ from frozen parents"):
        i2_geometry_from_dict(json.loads(json.dumps(asdict(recipe))))
