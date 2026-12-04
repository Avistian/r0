"""Optional v2 policy binds activation catalogs without changing v1 choices."""

import json
from dataclasses import asdict

import numpy as np
import pytest

from r0.modules import priors as p


def test_v2_activation_catalogs_share_owned_gamma_vectors_and_replay() -> None:
    policy = p.DirichletCatalogPolicy(3.0, 5.0, activation_concentration=7.0).encode()
    assert policy == "dirichlet-catalog-v2/[3.0,5.0,7.0]"
    context = p.JointSamplingContext(np.random.default_rng(42), categorical_policy=policy)
    plans = [
        p.sample_joint_activation(context, f"node{i}", selector="standard" if i < 4 else "plain")
        for i in range(8)
    ]
    record = context.freeze()
    preferences = {pref.request.name: pref for pref in record.categorical.preferences}
    assert {"act_type", "act_type_plain", "acts_torch"}.issubset(preferences)
    for name in ("act_type", "act_type_plain", "acts_torch"):
        weights = preferences[name].weights
        assert weights is not None
        assert asdict(weights)["concentration"] == 7.0
        assert asdict(weights)["version"] == "dirichlet-catalog-weights-v1"
    for plan in plans:
        plan.validate(record)
        assert (
            p.joint_activation_plan_from_dict(
                json.loads(json.dumps(asdict(plan))), decisions=record
            )
            == plan
        )
    assert p.joint_sampling_from_dict(json.loads(json.dumps(asdict(record)))) == record
    raw = asdict(record.categorical)
    raw["limits"]["max_parameters"] = record.categorical.parameter_count - 1
    with pytest.raises(ValueError, match="parameter"):
        p.categorical_preferences_from_dict(raw)


def test_v1_encoding_and_activation_polynomial_law_remain_unchanged() -> None:
    policy = p.DirichletCatalogPolicy(3.0, 5.0).encode()
    assert policy == "dirichlet-catalog-v1/[3.0,5.0]"
    context = p.JointSamplingContext(np.random.default_rng(42), categorical_policy=policy)
    p.sample_joint_activation(context, "node")
    assert all(
        asdict(pref.weights)["version"] != "dirichlet-catalog-weights-v1"
        for pref in context.freeze().categorical.preferences
        if pref.weights is not None
    )


@pytest.mark.parametrize("value", [0.0, float("nan"), float("inf"), -1.0])
def test_invalid_activation_total_concentration_refuses(value: float) -> None:
    with pytest.raises(ValueError, match="concentration"):
        p.DirichletCatalogPolicy(3.0, 5.0, activation_concentration=value)
