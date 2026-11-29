"""Fixed mechanism policies preserve legacy mixed bytes and unconditioned draws."""

import hashlib
import json
from dataclasses import asdict, replace

import numpy as np
import pytest

from r0.modules import priors as p
from r0.modules.priors.lib.generator_snapshot import snapshot_generator
from r0.modules.priors.lib.tabicl_group_decoding import tabicl_subgroup_from_dict
from r0.modules.priors.lib.tabicl_group_prior import (
    sample_tabicl_group_prior,
    sample_tabicl_subgroup,
)

# Captured before policy implementation with canonical sorted compact JSON.
LEGACY = {
    "PCG64": "5386f86098110eed1d48cd616b781a14927cc72df4ebc59fca2421ae2b4156d3",
    "PCG64DXSM": "dcc6f98d509796fb7fd309a80d3285cfb79c77e34c433c97b6cec446f9e7da82",
    "Philox": "41d263102fb4e64d6b67677df6a9c2027ea2a9c61847cc8447574dd623075eba",
    "SFC64": "44406767407447fad4cdcb2df457cb7d058142e702be616f507b348c084261ce",
    "MT19937": "086e74871cb671e2ffb718b9d0621f25bb02fcf2db192a96049797ca403e764e",
}


@pytest.mark.parametrize("engine", list(LEGACY))
def test_fixed_policies_keep_common_draws_and_legacy_hash(engine: str):
    factory = getattr(np.random, engine)
    group = sample_tabicl_group_prior(7, rng=np.random.Generator(factory(41)))
    mixed = sample_tabicl_subgroup(group, 3, rng=np.random.Generator(factory(23)))
    document = json.dumps(asdict(mixed), sort_keys=True, separators=(",", ":"))
    assert hashlib.sha256(document.encode()).hexdigest() == LEGACY[engine]
    assert mixed.mechanism_policy == "mix"
    assert "mechanism_policy" not in asdict(mixed)
    for policy in ("mlp", "tree"):
        rng = np.random.Generator(factory(23))
        fixed = sample_tabicl_subgroup(group, 3, rng=rng, mechanism_policy=policy)
        oracle = np.random.Generator(factory(23))
        # Five scalar realization quantiles, then the two shared-shape Gamma draws.
        for _ in range(5):
            oracle.random()
        ga = oracle.gamma(group.dropout_shapes[0])
        gb = oracle.gamma(group.dropout_shapes[1])
        assert fixed.dropout == 0.9 * ga / (ga + gb)
        assert fixed.final == snapshot_generator(oracle) == snapshot_generator(rng)
        assert fixed.values == mixed.values
        assert fixed.dropout == mixed.dropout
        assert fixed.raw == mixed.raw[:-1]
        assert mixed.raw[-1].role == "subgroup-family"
        assert fixed.mechanism == fixed.mechanism_policy == policy
        assert fixed.version == f"tabicl-9530bd6-subgroup-fixed-{policy}-v1"
        assert len(fixed.raw) == 7
        mixed_slot = oracle.choice(2, p=(0.7, 0.3))
        assert mixed.mechanism == ("mlp", "tree")[mixed_slot]
        assert mixed.final == snapshot_generator(oracle)
        assert tabicl_subgroup_from_dict(json.loads(json.dumps(asdict(fixed)))) == fixed
    assert tabicl_subgroup_from_dict(json.loads(document)) == mixed


def test_invalid_policy_rejects_without_draws_and_decoder_rejects_tampering():
    group = sample_tabicl_group_prior(0, rng=np.random.default_rng(41))
    rng = np.random.default_rng(1)
    before = snapshot_generator(rng)
    with pytest.raises(ValueError, match="policy"):
        sample_tabicl_subgroup(group, 0, rng=rng, mechanism_policy="condition-on-mlp")
    assert snapshot_generator(rng) == before
    fixed = sample_tabicl_subgroup(group, 0, rng=rng, mechanism_policy="mlp")
    mutations: tuple[tuple[str, object], ...] = (
        ("mechanism", "tree"),
        ("version", "tabicl-9530bd6-subgroup-v1"),
        ("version", "tabicl-9530bd6-subgroup-fixed-tree-v1"),
        ("version", "unknown-v1"),
        ("raw", []),
    )
    for field, value in mutations:
        document = json.loads(json.dumps(asdict(fixed)))
        document[field] = value
        with pytest.raises(ValueError, match="version|replay"):
            tabicl_subgroup_from_dict(document)
    with pytest.raises(ValueError, match="replay"):
        replace(fixed, mechanism="tree")


def test_pure_mlp_is_usable_by_scalar_constructor_and_tree_rejects():
    group = sample_tabicl_group_prior(0, rng=np.random.default_rng(41))
    mlp = sample_tabicl_subgroup(group, 1, rng=np.random.default_rng(1), mechanism_policy="mlp")
    tree = sample_tabicl_subgroup(group, 1, rng=np.random.default_rng(1), mechanism_policy="tree")
    task = p.LinearRecipe(rows=16, context_rows=8, features=2, signal_features=2, active_features=2)
    streams = {
        name + "_rng": np.random.default_rng(100 + index)
        for index, name in enumerate(
            ("named", "weight", "noise", "root_model", "root_selection", "population", "activation")
        )
    }
    result = p.sample_tabicl_scalar_mlp(
        mlp,
        task,
        seed=33,
        task_id=42,
        named_rng=streams["named_rng"],
        weight_rng=streams["weight_rng"],
        noise_rng=streams["noise_rng"],
        root_model_rng=streams["root_model_rng"],
        root_selection_rng=streams["root_selection_rng"],
        population_rng=streams["population_rng"],
        activation_rng=streams["activation_rng"],
    )
    assert result.subgroup == mlp
    result.validate_custody()
    before = {name: snapshot_generator(rng) for name, rng in streams.items()}
    with pytest.raises(ValueError, match="noncausal MLP"):
        p.sample_tabicl_scalar_mlp(
            tree,
            task,
            seed=33,
            task_id=42,
            named_rng=streams["named_rng"],
            weight_rng=streams["weight_rng"],
            noise_rng=streams["noise_rng"],
            root_model_rng=streams["root_model_rng"],
            root_selection_rng=streams["root_selection_rng"],
            population_rng=streams["population_rng"],
            activation_rng=streams["activation_rng"],
        )
    assert before == {name: snapshot_generator(rng) for name, rng in streams.items()}
