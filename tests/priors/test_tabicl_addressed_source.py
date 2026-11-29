"""Dynamic source shape/family/causal composition, budgets and archive identity."""

import importlib
import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.generator_snapshot import snapshot_generator
from r0.modules.priors.lib.tabicl_addressed_source import (
    TabICLAddressedSource,
    sample_tabicl_addressed_source,
)
from r0.modules.priors.lib.tabicl_addressed_source_output import (
    tabicl_addressed_source_from_dict,
    tabicl_source_request_from_dict,
)
from r0.modules.priors.lib.tabicl_addressing import TabICLAddressing
from r0.modules.priors.lib.tabicl_causal_mlp import TabICLCausalMLP
from r0.modules.priors.lib.tabicl_converted_mlp import TabICLConvertedMLP
from r0.modules.priors.lib.tabicl_group_prior import TabICLSubgroup
from r0.modules.priors.lib.tabicl_shape_options import TabICLShapeOptions
from r0.modules.priors.lib.tabicl_shape_records import TabICLShapeRecord
from r0.modules.priors.lib.tabicl_shape_sampling import sample_tabicl_shape
from r0.modules.priors.lib.tabicl_source_binding import (
    inner_binding,
    source_conversion,
    source_rng,
    source_subgroup,
)
from r0.modules.priors.lib.tabicl_source_request import TabICLSourceRequest
from r0.modules.priors.lib.tabicl_subgroup_tree import TabICLSubgroupTree


def source_request(policy: str = "mlp", causal: bool = True, maximum: int = 0):
    return TabICLSourceRequest(
        TabICLAddressing(0, logical_batch_size=7, group_size=3, subgroup_size=2),
        TabICLShapeOptions(
            min_features=2,
            max_features=4,
            min_seq_len=16,
            max_seq_len=24,
            min_train_size=0.5,
            max_train_size=0.5,
        ),
        max_classes=maximum,
        mechanism_policy=policy,
        is_causal=causal,
    )


@pytest.fixture(
    scope="module",
    params=[
        ("mlp", True, 3, 0),
        ("mlp", True, 3, 2),
        ("mlp", True, 10, 10),
        ("mlp", False, 3, 0),
        ("tree", True, 5, 2),
        ("mix", True, 5, 0),
        ("mix", True, 3, 0),
    ],
)
def sampled(request: pytest.FixtureRequest):
    policy, causal, task_id, maximum = request.param
    specification = source_request(policy, causal, maximum)
    return sample_tabicl_addressed_source(specification, task_id=task_id, episode_seed=33)


def test_actual_shape_causal_family_streams_and_reserved_budget(sampled: TabICLAddressedSource):
    inner = sampled.inner
    subgroup, carrier, options, identity, initial, wanted, _ = inner_binding(inner, sampled.address)
    assert carrier == sampled.shape.carrier_task()
    assert identity == (33, sampled.task_id)
    assert initial == wanted
    assert subgroup.group.is_causal is sampled.request.is_causal
    assert options == source_conversion(
        sampled.request, sampled.shape, sampled.class_count, subgroup
    )
    assert inner.limits.parameters < sampled.limits.parameters
    assert inner.limits.working_bytes < sampled.limits.working_bytes
    assert options.classes == sampled.class_count.classes
    if sampled.request.max_classes == 10:
        assert sampled.task.task_type == "multiclass"
        assert options.classes == 10
    if sampled.mechanism == "tree":
        assert isinstance(inner, TabICLSubgroupTree)
    elif sampled.request.is_causal:
        assert isinstance(inner, TabICLCausalMLP)
        assert inner.realization.network.request.input_width == int(subgroup.value("num_causes"))
    else:
        assert isinstance(inner, TabICLConvertedMLP)


def test_class_count_precedes_mechanism(
    sampled: TabICLAddressedSource, monkeypatch: pytest.MonkeyPatch
):
    import r0.modules.priors.lib.tabicl_addressed_source as module

    sampler = module.sample_tabicl_class_count_record
    calls: list[str] = []

    def classes(*args: Any, **kwargs: Any):
        calls.append("class")
        return sampler(*args, **kwargs)

    def inner(*args: Any, **kwargs: Any):
        calls.append("mechanism")
        raise RuntimeError("construction boundary reached")

    monkeypatch.setattr(module, "sample_tabicl_class_count_record", classes)
    monkeypatch.setattr(module, "sample_source_inner", inner)
    with pytest.raises(RuntimeError, match="construction boundary"):
        sample_tabicl_addressed_source(sampled.request, task_id=sampled.task_id, episode_seed=33)
    assert calls == ["class", "mechanism"]


def test_public_saved_replay_without_backend_and_corruption(
    sampled: TabICLAddressedSource, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    original = importlib.import_module

    def no_backend(name: str, *args: Any, **kwargs: Any):
        if name == "xgboost":
            raise AssertionError("saved tree must not import/refit backend")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(importlib, "import_module", no_backend)
    payload = json.loads(json.dumps(asdict(sampled)))
    decoded = p.recipe_from_dict(payload)
    assert decoded == sampled
    task = p.generate_task(decoded, seed=33, task_id=sampled.task_id)
    assert task.inputs.shape == (sampled.shape.rows, sampled.shape.max_features)
    assert len(task.context_indices) == sampled.shape.context_rows
    path = tmp_path / "source.zip"
    g.save_group(path, [(sampled.task_id, task)], max_bytes=32_000_000)
    saved = next(g.load_group(path))
    assert saved.recipe_json == task.recipe_json
    assert torch.equal(saved.inputs, task.inputs)
    trace = p.explain_generation(saved, [sampled.shape.rows - 1, 0, 0])
    assert trace["signal_max_error"] == trace["target_max_error"] == 0
    with pytest.raises(ValueError, match="identity"):
        p.generate_task(decoded, seed=34, task_id=sampled.task_id)
    altered = task.targets + 1
    if sampled.class_count.classes:
        altered %= sampled.class_count.classes
    with pytest.raises(ValueError, match="tensors"):
        p.explain_generation(replace(task, targets=altered), [0])
    wrong = json.loads(json.dumps(payload))
    wrong["shape"]["sequence"]["rows"] += 1
    with pytest.raises(ValueError, match="replay"):
        tabicl_addressed_source_from_dict(wrong)
    with pytest.raises(ValueError, match="identity"):
        replace(sampled, task_id=sampled.task_id + 1)
    wrong = json.loads(json.dumps(payload))
    wrong["request"]["is_causal"] = not sampled.request.is_causal
    with pytest.raises(ValueError, match="mode|controls"):
        tabicl_addressed_source_from_dict(wrong)


@pytest.mark.parametrize("engine", ["PCG64", "PCG64DXSM", "Philox", "SFC64", "MT19937"])
def test_owner_boundaries_order_and_fixed_width_readout(engine: str):
    specification = source_request("mix")
    specification = replace(
        specification, addressing=replace(specification.addressing, engine=engine)
    )
    records: list[tuple[TabICLShapeRecord, TabICLSubgroup]] = []
    for task_id in (0, 1, 2, 3, 4, 5, 6, 7):
        address = specification.addressing.address(task_id, episode_seed=33)
        records.append(
            (
                sample_tabicl_shape(specification.shape_options, address),
                source_subgroup(specification, address),
            )
        )
    assert records[0][0].sequence == records[6][0].sequence
    assert records[0][0].subgroup == records[1][0].subgroup
    assert records[3][1] == records[4][1]
    assert records[6][0].sequence.initial != records[7][0].sequence.initial
    for i in reversed(range(8)):
        address = specification.addressing.address(i, episode_seed=33)
        assert (
            sample_tabicl_shape(specification.shape_options, address),
            source_subgroup(specification, address),
        ) == records[i]
    first = TabICLAddressing(1 + 2**32, engine=engine).address(0, episode_seed=2)
    second = TabICLAddressing(1, engine=engine).address(0, episode_seed=1 + 2 * 2**32)
    assert snapshot_generator(source_rng(first, "readout")) != snapshot_generator(
        source_rng(second, "readout")
    )
    expected = np.random.Generator(
        getattr(np.random, engine)(np.random.SeedSequence([0x53434D52, 1, 1, 1, 2, 0, 0, 0]))
    )
    assert snapshot_generator(source_rng(first, "readout")) == snapshot_generator(expected)
    assert snapshot_generator(source_rng(first, "weight")) == snapshot_generator(
        first.rng("weight")
    )


def test_invalid_shape_and_outer_budget_reject_before_tree_fit(monkeypatch: pytest.MonkeyPatch):
    import r0.modules.priors.lib.tabicl_subgroup_tree as module

    def fail(*args: Any, **kwargs: Any):
        raise AssertionError("must reject before backend fitting")

    monkeypatch.setattr(module, "fit_population_xgboost", fail)
    specification = source_request("tree")
    rounded = replace(
        specification,
        shape_options=replace(
            specification.shape_options, min_seq_len=None, max_seq_len=16, seq_lens_multiple_of=32
        ),
    )
    with pytest.raises(ValueError, match="sizes"):
        sample_tabicl_addressed_source(rounded, task_id=3, episode_seed=33)
    bounded = replace(specification, limits=CausalLimits(parameters=64))
    with pytest.raises(ValueError, match="limit|budget"):
        sample_tabicl_addressed_source(bounded, task_id=3, episode_seed=33)
    long = replace(
        specification,
        shape_options=replace(specification.shape_options, min_seq_len=None, max_seq_len=1025),
    )
    with pytest.raises(ValueError, match="1024"):
        sample_tabicl_addressed_source(long, task_id=3, episode_seed=33)


def test_request_decoder_and_nested_frozen_mutation():
    specification = source_request()
    assert (
        tabicl_source_request_from_dict(json.loads(json.dumps(asdict(specification))))
        == specification
    )
    altered = replace(specification.shape_options)
    object.__setattr__(altered, "version", "tampered")
    with pytest.raises(ValueError, match="shape"):
        replace(specification, shape_options=altered)
