"""Frozen parent-member continuation of the retained I2 proposal scope."""

import copy
import json
from dataclasses import asdict

import numpy as np
import pytest
import torch
from numpy.typing import NDArray

from r0.modules import priors as p


def controls(*, family: str = "lin", reduction: str = "sum", pipeline: bool = False):
    proposals = p.I2GraphProposalRequest(
        min_nodes=3,
        max_nodes=3,
        groups=(p.FeatureGroup("x", 1), p.FeatureGroup("y", 1)),
        subsample=False,
        offset=1e100,
        filter_unpredictable_graphs=False,
        proposal_limit=1,
    )
    function = p.JointFunctionPrior(functions=family, discretization_centers=2)
    composition = p.ParentCompositionPrior(
        source="extension" if reduction in ("weighted", "mlp") else "tabiclv2",
        mode="concat" if reduction == "concat" else "aggregate",
        aggregation="sample" if reduction == "concat" else reduction,
    )
    geometry = p.GeometryParentRequest(
        p.CauchyGraphPrior(3, 1e100),
        p.LinearRecipe(rows=16, context_rows=8, features=1, signal_features=1, active_features=1),
        subsample=False,
        width_prior=p.JointWidthPrior(1, 2),
        calibration_rows=4,
        root_prior=p.JointRootPrior(families=("gaussian",), function=function),
        function_prior=function,
        composition=composition,
        pipeline_prior=p.JointPipelinePrior() if pipeline else None,
    )
    return p.I2ParentGeometryRequest(proposals, geometry)


def sample(request: p.I2ParentGeometryRequest):
    rngs = [np.random.default_rng(s) for s in (8, 2, 5, 6)]
    result = p.sample_i2_geometry(
        request, named_rng=rngs[0], raw_rng=rngs[1], calibration_rng=rngs[2], fit_rng=rngs[3]
    )
    assert isinstance(result, p.SampledI2ParentGeometry)
    return result


@pytest.mark.parametrize("reduction", ["concat", "sum", "product", "max", "logsumexp", "weighted"])
def test_parent_equations_and_frozen_roundtrip(reduction: str, monkeypatch: pytest.MonkeyPatch):
    recipe = sample(controls(reduction=reduction))
    assert recipe.graph is not None
    import r0.modules.priors.lib.joint_graph_materialization as materialization

    def forbidden(*args: object, **kwargs: object):
        raise AssertionError("no frozen parent/function refit")

    monkeypatch.setattr(materialization, "materialize_parent_function", forbidden)
    monkeypatch.setattr(materialization, "materialize_joint_root", forbidden)
    restored = p.recipe_from_dict(json.loads(json.dumps(asdict(recipe))))
    assert restored == recipe
    before = p.generate_task(recipe, seed=19, task_id=23)
    after = p.generate_task(restored, seed=19, task_id=23)
    assert torch.equal(before.inputs, after.inputs)
    assert torch.equal(before.targets, after.targets)
    # Independent parent slice/reduction arithmetic on fixed unseen coordinates.
    function = recipe.runtime.nodes[-1].function
    if isinstance(function, p.FrozenParentFunction):
        x = torch.arange(3 * function.input_width, dtype=torch.float64).reshape(3, -1) / 10
        members: list[NDArray[np.float64]] = []
        offset = 0
        for child in function.children:
            width = child.input_width
            members.append(p.evaluate_frozen_function(child, x[:, offset : offset + width]).numpy())
            offset += width
        stack = np.stack(members)
        expected = {
            "sum": lambda: stack.sum(0),
            "product": lambda: stack.prod(0),
            "max": lambda: stack.max(0),
            "logsumexp": lambda: np.log(np.exp(stack - stack.max(0)).sum(0)) + stack.max(0),
            "weighted": lambda: (stack * np.asarray(function.weights)[:, None, None]).sum(0),
        }[reduction]()
        np.testing.assert_allclose(
            p.evaluate_frozen_function(function, x).numpy(), expected, rtol=1e-12, atol=1e-12
        )


def test_fitted_parent_inputs_pipeline_and_tamper(monkeypatch: pytest.MonkeyPatch):
    recipe = sample(controls(family="disc", pipeline=True))
    assert recipe.graph is not None
    assert recipe.graph.calibrations
    import r0.modules.priors.lib.parent_function_realization as materialization

    def forbidden(*args: object, **kwargs: object):
        raise AssertionError("no child refit")

    monkeypatch.setattr(materialization, "materialize_joint_function", forbidden)
    data = json.loads(json.dumps(asdict(recipe)))
    assert p.recipe_from_dict(data) == recipe
    changed = copy.deepcopy(data)
    changed["graph"]["calibrations"][-1]["role"] = "joint-fit"
    with pytest.raises(ValueError, match="differs|invalid|receipt|population|role"):
        p.recipe_from_dict(changed)
    changed = copy.deepcopy(data)
    changed["pipelines"][0]["calibration"]["sample"][0][0] += 1
    with pytest.raises(ValueError, match="differs"):
        p.recipe_from_dict(changed)
