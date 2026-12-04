"""Named Kumo cluster profiles retain norm and log-width sampling decisions."""

import json
from dataclasses import asdict

import numpy as np
import pytest

from r0.modules import priors as p


@pytest.mark.parametrize("norm", [1, 2])
def test_kumo_cluster_plan_binds_norm_and_explicit_width_law(norm: int) -> None:
    spec = p.KumoClusterSpec(norm, 0.2, 0.8, 2.0)
    prior = p.JointFunctionPrior(functions=spec.token())
    context = p.JointSamplingContext(np.random.default_rng(39), mode="local")
    plan = p.sample_joint_function(
        context, "cluster", input_width=2, output_width=1, calibration_rows=4, prior=prior
    )
    assert plan.family == "em"
    values = dict(plan.parameters)
    assert values["distance_p"] == norm
    assert values["distance_q"] == 2.0
    assert 0.2 <= values["spread_factor"] <= 0.8
    record = context.freeze()
    plan.validate(record)
    restored = p.joint_function_plan_from_dict(
        json.loads(json.dumps(asdict(plan))), decisions=record
    )
    assert restored == plan
    assert asdict(restored.prior) == asdict(prior)


def test_kumo_cluster_catalog_preserves_each_selected_slot_contract() -> None:
    first = p.KumoClusterSpec(1, 0.1, 0.1, 1.0)
    second = p.KumoClusterSpec(2, 0.4, 0.9, 2.0)
    prior = p.JointFunctionPrior(functions=f"{first.token()},{second.token()},lin")
    observed: set[float | bool] = set()
    for seed in range(20):
        context = p.JointSamplingContext(np.random.default_rng(seed), mode="local")
        plan = p.sample_joint_function(
            context, "node", input_width=2, output_width=1, calibration_rows=4, prior=prior
        )
        plan.validate(context.freeze())
        if plan.family == "em":
            v = dict(plan.parameters)
            observed.add(v["distance_p"])
            assert (
                (v["spread_factor"] == 0.1)
                if v["distance_p"] == 1
                else (0.4 <= v["spread_factor"] <= 0.9)
            )
    assert observed == {1, 2}


@pytest.mark.parametrize("norm", [1, 2])
def test_kumo_cluster_realization_matches_literal_distances_and_widths(norm: int) -> None:
    import torch

    context = p.JointSamplingContext(np.random.default_rng(39), mode="local")
    prior = p.JointFunctionPrior(
        functions=p.KumoClusterSpec(norm, 0.2, 0.8, 2.0).token(),
        matrix=p.JointMatrixPrior(families=("gaussian",)),
    )
    plan = p.sample_joint_function(
        context, "cluster", input_width=2, output_width=1, calibration_rows=4, prior=prior
    )
    sample = np.array([[-2.0, 1.0], [0.0, 4.0], [2.0, -1.0], [1.0, 0.0]])
    result = p.materialize_joint_function(
        plan,
        context.freeze(),
        rng=np.random.default_rng(51),
        fit_rng=np.random.default_rng(52),
        calibration=sample,
        calibration_id="kumo-cluster-independent",
    )
    assert isinstance(result, p.JointEMFunctionRealization)
    centers = sample[list(result.anchor_rows)] + np.asarray(result.center_gaussian)
    scales = np.exp(
        float(dict(plan.parameters)["spread_factor"]) * np.asarray(result.spread_gaussian)
    )
    np.testing.assert_array_equal(result.function.centers, centers)
    np.testing.assert_allclose(result.function.scales, scales)
    query = np.array([[0.3, -0.7], [2.4, 1.2], [-3.0, -2.0]])
    distances = (np.abs(query[:, None, :] - centers[None, :, :]) ** norm).sum(axis=2) ** (1 / norm)
    logits = -0.5 * np.log(2 * np.pi * scales**2) - (distances / scales) ** 2
    masses = np.exp(logits - logits.max(axis=1, keepdims=True))
    probabilities = masses / masses.sum(axis=1, keepdims=True)
    expected = probabilities @ np.asarray(result.function.linear.matrix).T
    np.testing.assert_allclose(
        p.evaluate_frozen_function(result.function, torch.tensor(query)).numpy(),
        expected,
        rtol=1e-12,
        atol=1e-12,
    )
    restored = p.joint_function_realization_from_dict(
        json.loads(json.dumps(asdict(result))), decisions=context.freeze()
    )
    assert restored == result


def test_kumo_products_keep_declared_cluster_profiles_in_child_catalog() -> None:
    spec = p.KumoClusterSpec(2, 0.3, 0.7, 1.0)
    prior = p.JointFunctionPrior(functions=f"prod,kumo-prod,{spec.token()}")
    kumo_slot = next(slot for slot in prior.request().choices if prior.is_kumo_slot(slot))
    child = prior.child_prior(kumo_slot)
    assert spec.token() in child.product_children
    assert "em" not in child.product_children
    legacy_slot = next(
        slot
        for slot in prior.request().choices
        if prior.family(slot) == "prod" and not prior.is_kumo_slot(slot)
    )
    assert prior.child_prior(legacy_slot).product_children == ("gp", "tree", "disc", "lin", "quad")


@pytest.mark.parametrize(
    "args",
    [(3, 0.0, 1.0, 1.0), (1, -0.1, 1.0, 1.0), (1, 0.0, float("inf"), 1.0), (1, 0.0, 1.0, 3.0)],
)
def test_kumo_cluster_refuses_invalid_profile_before_sampling(
    args: tuple[int, float, float, float],
) -> None:
    with pytest.raises(ValueError, match="Kumo cluster"):
        p.KumoClusterSpec(*args)
