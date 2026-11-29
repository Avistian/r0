"""Subgroup family ownership, addressed branch custody and strict saved replay."""

import importlib
import json
from dataclasses import asdict, replace
from typing import Any

import numpy as np
import pytest
import torch

from r0.modules import priors as p
from r0.modules.priors.lib.generator_snapshot import snapshot_generator
from r0.modules.priors.lib.linear import LinearRecipe
from r0.modules.priors.lib.tabicl_addressing import TabICLAddressing
from r0.modules.priors.lib.tabicl_fixed_mlp import (
    TabICLFixedMLPRequest,
    sample_tabicl_addressed_mlp,
)
from r0.modules.priors.lib.tabicl_fixed_scm import (
    TabICLAddressedSCM,
    TabICLFixedSCMRequest,
    sample_tabicl_addressed_scm,
    scm_subgroup,
)
from r0.modules.priors.lib.tabicl_fixed_scm_output import (
    tabicl_addressed_scm_from_dict,
    tabicl_fixed_scm_request_from_dict,
)
from r0.modules.priors.lib.tabicl_scm_addressing import tabicl_tree_rng
from r0.modules.priors.lib.tabicl_subgroup_tree import TREE_STREAMS


def specification(maximum: int = 0, *, engine: str = "PCG64", policy: str = "mix"):
    return TabICLFixedSCMRequest(
        TabICLAddressing(0, logical_batch_size=7, group_size=3, subgroup_size=2, engine=engine),
        LinearRecipe(rows=16, context_rows=8, features=2, signal_features=2, active_features=2),
        4,
        max_classes=maximum,
        mechanism_policy=policy,
    )


@pytest.mark.parametrize("engine", ["PCG64", "PCG64DXSM", "Philox", "SFC64", "MT19937"])
def test_group_tail_and_family_ownership_without_table_construction(engine: str):
    request = specification(engine=engine)
    subgroups = [scm_subgroup(request, i, 33) for i in range(8)]
    assert subgroups[0] == subgroups[1]
    assert subgroups[3] == subgroups[4]
    assert [request.addressing.address(i, episode_seed=33).coordinates for i in range(8)] == [
        (0, 0, 0),
        (0, 0, 0),
        (0, 0, 1),
        (0, 1, 0),
        (0, 1, 0),
        (0, 1, 1),
        (0, 2, 0),
        (1, 0, 0),
    ]
    for subgroup in subgroups:
        oracle = subgroup.initial.restore()
        for _ in range(5):
            oracle.random()
        oracle.gamma(subgroup.group.dropout_shapes[0])
        oracle.gamma(subgroup.group.dropout_shapes[1])
        assert subgroup.mechanism == ("mlp", "tree")[int(oracle.choice(2, p=(0.7, 0.3)))]
        assert subgroup.final == snapshot_generator(oracle)
    fixed = scm_subgroup(replace(request, mechanism_policy="tree"), 0, 33)
    assert fixed.mechanism == "tree"
    assert fixed.raw == subgroups[0].raw[:-1]
    assert fixed.values == subgroups[0].values
    for role in TREE_STREAMS:
        a = TabICLAddressing(1 + 2**32, engine=engine).address(0, episode_seed=2)
        b = TabICLAddressing(1, engine=engine).address(0, episode_seed=1 + 2 * 2**32)
        assert snapshot_generator(tabicl_tree_rng(a, role)) != snapshot_generator(
            tabicl_tree_rng(b, role)
        )
    address = request.addressing.address(3, episode_seed=33)
    expected = np.random.Generator(
        getattr(np.random, engine)(np.random.SeedSequence([0x53434D54, 1, 0, 0, 0, 33, 0, 3, 0]))
    )
    assert snapshot_generator(tabicl_tree_rng(address, "architecture")) == snapshot_generator(
        expected
    )
    assert snapshot_generator(tabicl_tree_rng(address, "conversion")) != snapshot_generator(
        address.rng("conversion")
    )


@pytest.fixture(scope="module", params=[(3, 0), (3, 2), (10, 10), (5, 0), (5, 2), (7, 10)])
def sampled(request: pytest.FixtureRequest):
    task_id, maximum = request.param
    return sample_tabicl_addressed_scm(specification(maximum), task_id=task_id, episode_seed=33)


def test_branch_class_order_and_inner_binding(
    sampled: TabICLAddressedSCM, monkeypatch: pytest.MonkeyPatch
):
    import r0.modules.priors.lib.tabicl_fixed_scm as module

    calls: list[str] = []
    class_sampler = module.sample_tabicl_class_count_record
    mlp_sampler, tree_sampler = module.sample_tabicl_scalar_mlp, module.sample_tabicl_subgroup_tree

    def classes(*args: Any, **kwargs: Any):
        calls.append("class")
        return class_sampler(*args, **kwargs)

    def mlp(*args: Any, **kwargs: Any):
        calls.append("mlp")
        return mlp_sampler(*args, **kwargs)

    def tree(*args: Any, **kwargs: Any):
        calls.append("tree")
        return tree_sampler(*args, **kwargs)

    monkeypatch.setattr(module, "sample_tabicl_class_count_record", classes)
    monkeypatch.setattr(module, "sample_tabicl_scalar_mlp", mlp)
    monkeypatch.setattr(module, "sample_tabicl_subgroup_tree", tree)
    repeated = sample_tabicl_addressed_scm(
        sampled.request, task_id=sampled.task_id, episode_seed=33
    )
    assert calls[:2] == ["class", sampled.mechanism]
    assert repeated == sampled
    assert sampled.mechanism == ("mlp" if sampled.task_id in (3, 10) else "tree")
    assert sampled.recipe.conversion.options.classes == sampled.class_count.classes
    if sampled.request.max_classes == 10:
        assert sampled.class_count.classes == 10
        assert sampled.task.task_type == "multiclass"
    assert sampled.class_count.initial == snapshot_generator(sampled.address.rng("class-count"))


def test_no_backend_replay_inspection_and_tampering(
    sampled: TabICLAddressedSCM, monkeypatch: pytest.MonkeyPatch
):
    original_import = importlib.import_module

    def no_backend(name: str, *args: Any, **kwargs: Any):
        if name == "xgboost":
            raise AssertionError("saved SCM must not refit")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(importlib, "import_module", no_backend)
    payload = json.loads(json.dumps(asdict(sampled)))
    decoded = p.recipe_from_dict(payload)
    assert decoded == sampled
    task = p.generate_task(decoded, seed=33, task_id=sampled.task_id)
    result = p.explain_generation(task, [15, 0, 15])
    assert result["signal_max_error"] == result["target_max_error"] == 0
    assert task.inputs.shape == (16, 4)
    assert task.targets.dtype == (torch.int64 if sampled.class_count.classes else torch.float64)
    with pytest.raises(ValueError, match="identity"):
        p.generate_task(decoded, seed=34, task_id=sampled.task_id)
    with pytest.raises(ValueError, match="identity|request|selection"):
        replace(sampled, task_id=sampled.task_id + 1)
    changed = task.targets + 1
    if sampled.class_count.classes:
        changed %= sampled.class_count.classes
    with pytest.raises(ValueError, match="tensors"):
        p.explain_generation(replace(task, targets=changed), [0])
    altered_address = replace(sampled.request.addressing)
    object.__setattr__(altered_address, "version", "tampered")
    with pytest.raises(ValueError, match="addressing"):
        replace(sampled.request, addressing=altered_address)
    for field, value in (
        ("task_id", sampled.task_id + 1),
        ("episode_seed", 34),
        ("version", "unknown"),
    ):
        corrupted = {**payload, field: value}
        with pytest.raises(ValueError, match="identity|request|selection|version"):
            tabicl_addressed_scm_from_dict(corrupted)


def test_request_roundtrip_and_noncausal_scope():
    request = specification()
    assert tabicl_fixed_scm_request_from_dict(json.loads(json.dumps(asdict(request)))) == request
    with pytest.raises(ValueError, match="noncausal"):
        replace(request, mechanism_policy="causal")
    with pytest.raises(ValueError, match="noncausal"):
        replace(request, mechanism_policy="mlp")


def test_reordering_and_legacy_mlp_bytes():
    request = specification()
    legacy = TabICLFixedMLPRequest(request.addressing, request.task, 4, max_classes=0)
    before = json.dumps(
        asdict(sample_tabicl_addressed_mlp(legacy, task_id=3, episode_seed=33)), sort_keys=True
    )
    reverse = {i: sample_tabicl_addressed_scm(request, task_id=i, episode_seed=33) for i in (7, 6)}
    forward = {i: sample_tabicl_addressed_scm(request, task_id=i, episode_seed=33) for i in (6, 7)}
    assert reverse == forward
    after = json.dumps(
        asdict(sample_tabicl_addressed_mlp(legacy, task_id=3, episode_seed=33)), sort_keys=True
    )
    assert before == after
