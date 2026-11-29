"""Shared hyperlaw ownership, per-subgroup draws, and exact mutation rejection."""

import copy
import json
import math
from dataclasses import asdict, replace
from typing import Any

import numpy as np
import pytest
import torch
from scipy.special import ndtr, ndtri  # pyright: ignore[reportMissingTypeStubs]

from r0.modules import priors as p
from r0.modules.priors.lib.tabicl_group_decoding import (
    tabicl_group_prior_from_dict,
    tabicl_subgroup_from_dict,
)
from r0.modules.priors.lib.tabicl_group_prior import (
    sample_tabicl_group_prior,
    sample_tabicl_subgroup,
)


@pytest.mark.parametrize(
    "engine",
    [np.random.PCG64, np.random.PCG64DXSM, np.random.Philox, np.random.SFC64, np.random.MT19937],
)
def test_shared_scalar_laws_and_subgroup_oracle(engine: type[np.random.BitGenerator]):
    group = sample_tabicl_group_prior(2**54 + 1, rng=np.random.Generator(engine(41)))
    hyper_oracle = np.random.Generator(engine(41))
    catalog = (
        ("multiclass_type", 2),
        ("block_wise_dropout", 2),
        ("y_is_effect", 2),
        ("in_clique", 2),
        ("sort_features", 2),
        ("sampling", 3),
        ("pre_sample_cause_stats", 2),
        ("pre_sample_noise_std", 2),
    )
    expected_switches: list[tuple[str, tuple[float, ...], int]] = []
    for role, count in catalog:
        logits = (1.0, *map(float, hyper_oracle.uniform(-3.0, 5.0, count - 1)))
        weights = torch.softmax(torch.tensor(logits, dtype=torch.float32), 0).double().numpy()
        expected_switches.append(
            (role, logits, int(hyper_oracle.choice(count, p=weights / weights.sum())))
        )
    assert group.switches == tuple(expected_switches)
    assert group.activation_choice.logits == (1.0, *map(float, hyper_oracle.uniform(-5.0, 6.0, 55)))
    scalar_contract = (
        ("num_causes", 1.0, 12.0, 1.0, True),
        ("num_layers", 1.0, 6.0, 2.0, True),
        ("hidden_dim", 5.0, 130.0, 4.0, True),
        ("init_std", 0.01, 10.0, 0.0, False),
        ("noise_std", 0.0001, 0.3, 0.0, False),
    )
    for (role, low, high, offset, rounded), (actual_role, law) in zip(
        scalar_contract, group.scalar_laws, strict=True
    ):
        assert role == actual_role
        assert (law.prior.low, law.prior.high, law.prior.offset, law.prior.rounded) == (
            low,
            high,
            offset,
            rounded,
        )
        mean = math.exp(float(hyper_oracle.uniform(math.log(low), math.log(high))))
        sigma = mean * math.exp(float(hyper_oracle.uniform(math.log(0.01), 0.0)))
        assert (law.mean, law.sigma) == (mean, sigma)
    assert group.dropout_shapes == tuple(map(float, hyper_oracle.uniform(0.1, 5.0, 2)))
    np.testing.assert_equal(
        hyper_oracle.bit_generator.state, group.final.restore().bit_generator.state
    )
    rng = np.random.Generator(engine(23))
    oracle = np.random.Generator(engine(23))
    expected: list[tuple[str, float]] = []
    for role, law in group.scalar_laws:
        assert law.mean is not None
        assert law.sigma is not None
        q = float(oracle.random())
        lower, upper = ndtr(-law.mean / law.sigma), ndtr((1e6 - law.mean) / law.sigma)
        raw = law.mean + law.sigma * ndtri(lower + q * (upper - lower))
        expected.append((role, float(round(raw)) if law.prior.rounded else float(raw)))
    ga, gb = oracle.gamma(group.dropout_shapes[0]), oracle.gamma(group.dropout_shapes[1])
    dropout = 0.9 * ga / (ga + gb)
    mechanism = ("mlp", "tree")[int(oracle.choice(2, p=(0.7, 0.3)))]
    subgroup = sample_tabicl_subgroup(group, 7, rng=rng)
    for (role, raw), value in zip(expected, subgroup.values, strict=True):
        assert value.role == role
        assert value.law == dict(group.scalar_laws)[role]
        assert value.value == pytest.approx(raw + value.law.prior.offset, rel=1e-12, abs=1e-12)
    assert subgroup.dropout == dropout
    assert subgroup.mechanism == mechanism
    np.testing.assert_equal(rng.bit_generator.state, oracle.bit_generator.state)
    assert tabicl_group_prior_from_dict(json.loads(json.dumps(asdict(group)))) == group
    assert tabicl_subgroup_from_dict(json.loads(json.dumps(asdict(subgroup)))) == subgroup


def test_group_catalog_switches_and_hierarchical_ownership():
    group = sample_tabicl_group_prior(0, rng=np.random.default_rng(7))
    assert group.is_causal is False
    assert group.switch("sampling") in ("normal", "mixed", "uniform")
    assert group.switch("multiclass_type") in ("value", "rank")
    assert len(group.activation_choice.logits) == 56
    assert all(0.1 <= v <= 5 for v in group.dropout_shapes)
    assert all(
        logits[0] == 1 and all(-3 <= v <= 5 for v in logits[1:]) for _, logits, _ in group.switches
    )
    subgroups = [sample_tabicl_subgroup(group, i, rng=np.random.default_rng(i)) for i in range(12)]
    assert all(s.group == group for s in subgroups)
    assert len({s.dropout for s in subgroups}) == 12
    assert {s.mechanism for s in subgroups} == {"mlp", "tree"}
    assert all(
        tuple(v.law for v in s.values) == tuple(law for _, law in group.scalar_laws)
        for s in subgroups
    )
    for subgroup in subgroups:
        assert subgroup.value("num_layers") >= 2
        assert subgroup.value("hidden_dim") >= 4
        assert subgroup.value("num_causes") >= 1
    with pytest.raises(ValueError, match="unknown"):
        group.switch("missing")


def test_mutated_groups_and_subgroups_rejected():
    group = sample_tabicl_group_prior(1, rng=np.random.default_rng(5))
    subgroup = sample_tabicl_subgroup(group, 2, rng=np.random.default_rng(6))
    with pytest.raises(ValueError, match="replay"):
        replace(group, dropout_shapes=(1.0, 1.0))
    with pytest.raises(ValueError, match="replay"):
        replace(subgroup, mechanism="tree" if subgroup.mechanism == "mlp" else "mlp")
    raw = asdict(subgroup)
    raw["dropout"] += 0.01
    with pytest.raises(ValueError, match="replay"):
        tabicl_subgroup_from_dict(raw)


def test_group_raw_budget_failure_is_atomic():
    rng = np.random.default_rng(4)
    before = copy.deepcopy(rng.bit_generator.state)
    with pytest.raises(ValueError, match="limit|budget"):
        sample_tabicl_group_prior(0, rng=rng, raw_limits=p.RawDrawLimits(numbers=1))
    assert before == rng.bit_generator.state


def test_late_subgroup_failure_is_atomic(monkeypatch: pytest.MonkeyPatch):
    from r0.modules.priors.lib import tabicl_group_prior

    group = sample_tabicl_group_prior(0, rng=np.random.default_rng(4))
    actual = tabicl_group_prior.subgroup_values

    def fail(*args: Any, **kwargs: Any):
        actual(*args, **kwargs)
        raise ValueError("injected late failure")

    monkeypatch.setattr(tabicl_group_prior, "subgroup_values", fail)
    rng = np.random.default_rng(5)
    before = copy.deepcopy(rng.bit_generator.state)
    with pytest.raises(ValueError, match="injected"):
        sample_tabicl_subgroup(group, 0, rng=rng)
    assert before == rng.bit_generator.state
