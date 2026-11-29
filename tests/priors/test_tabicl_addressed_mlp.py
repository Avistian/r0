"""Logical grouping, class ownership, and fresh table replay across call order."""

import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.priors.lib.generator_snapshot import snapshot_generator
from r0.modules.priors.lib.tabicl_class_count import tabicl_class_count_from_dict


@pytest.mark.parametrize("engine", ["PCG64", "PCG64DXSM", "Philox", "SFC64", "MT19937"])
def test_logical_tails_and_stream_ownership(engine: str):
    policy = p.TabICLAddressing(
        41, logical_batch_size=7, group_size=3, subgroup_size=2, engine=engine
    )
    expected = [
        (0, 0, 0),
        (0, 0, 0),
        (0, 0, 1),
        (0, 1, 0),
        (0, 1, 0),
        (0, 1, 1),
        (0, 2, 0),
        (1, 0, 0),
    ]
    addresses = [policy.address(i, episode_seed=33) for i in range(8)]
    assert [a.coordinates for a in addresses] == expected
    assert [a.group_id for a in addresses] == [0, 0, 0, 1, 1, 1, 2, 3]
    assert snapshot_generator(addresses[0].rng("group")) == snapshot_generator(
        addresses[2].rng("group")
    )
    assert snapshot_generator(addresses[0].rng("subgroup")) == snapshot_generator(
        addresses[1].rng("subgroup")
    )
    assert snapshot_generator(addresses[0].rng("subgroup")) != snapshot_generator(
        addresses[2].rng("subgroup")
    )
    assert snapshot_generator(addresses[0].rng("weight")) != snapshot_generator(
        addresses[1].rng("weight")
    )
    expected_rng = np.random.Generator(
        getattr(np.random, engine)(np.random.SeedSequence([0x54414241, 4, 1, 41, 0, 33, 0, 7, 0]))
    )
    assert snapshot_generator(addresses[7].rng("weight")) == snapshot_generator(expected_rng)
    huge = policy.address(2**54 + 1, episode_seed=33)
    assert huge.group_id < 2**63
    assert snapshot_generator(huge.rng("noise")) != snapshot_generator(
        policy.address(2**54, episode_seed=33).rng("noise")
    )


@pytest.mark.parametrize("maximum", [0, 2, 10])
def test_class_count_record_and_oracle(maximum: int):
    rng = np.random.default_rng(0)
    oracle = np.random.default_rng(0)
    expected = (
        (2 + int(oracle.integers(maximum - 1)) if oracle.random() > 0.5 else 2) if maximum else 0
    )
    result = p.sample_tabicl_class_count_record(maximum, rng=rng)
    assert result.classes == expected
    assert result.final == snapshot_generator(oracle) == snapshot_generator(rng)
    assert (
        tabicl_class_count_from_dict(
            json.loads(json.dumps(asdict(result))), limits=p.CausalLimits()
        )
        == result
    )
    with pytest.raises(ValueError, match="replay"):
        replace(result, classes=result.classes + 1)
    if maximum == 0:
        assert result.raw == ()
        assert result.initial == result.final


def request():
    return p.TabICLFixedMLPRequest(
        p.TabICLAddressing(41, logical_batch_size=7, group_size=3, subgroup_size=2),
        p.LinearRecipe(rows=16, context_rows=8, features=2, signal_features=2, active_features=2),
        4,
    )


def test_fresh_tables_share_subgroup_but_keep_table_draws_and_archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import r0.modules.priors.lib.tabicl_fixed_mlp as module

    order: list[str] = []
    class_sampler = module.sample_tabicl_class_count_record
    model_sampler = module.sample_tabicl_scalar_mlp

    def classes(*args: Any, **kwargs: Any):
        order.append("class-count")
        return class_sampler(*args, **kwargs)

    def model(*args: Any, **kwargs: Any):
        order.append("mechanism")
        return model_sampler(*args, **kwargs)

    monkeypatch.setattr(module, "sample_tabicl_class_count_record", classes)
    monkeypatch.setattr(module, "sample_tabicl_scalar_mlp", model)
    specification = request()
    first = p.sample_tabicl_addressed_mlp(specification, task_id=0, episode_seed=33)
    second = p.sample_tabicl_addressed_mlp(specification, task_id=1, episode_seed=33)
    again = p.sample_tabicl_addressed_mlp(specification, task_id=0, episode_seed=33)
    assert first == again
    assert order == ["class-count", "mechanism"] * 3
    assert first.recipe.source.subgroup == second.recipe.source.subgroup
    assert (
        first.recipe.source.population.source.network
        != second.recipe.source.population.source.network
    )
    assert first.class_count.initial != second.class_count.initial
    decoded = p.recipe_from_dict(json.loads(json.dumps(asdict(first))))
    assert decoded == first
    task = p.generate_task(decoded, seed=33, task_id=0)
    assert len(task.classes) == first.class_count.classes
    assert task.inputs.shape == (16, 4)
    path = tmp_path / "addressed.zip"
    g.save_group(path, [(0, task)], max_bytes=32 * 1024**2)
    saved = next(g.load_group(path))
    assert saved.recipe_json == task.recipe_json
    assert torch.equal(saved.inputs, task.inputs)
    trace = p.explain_generation(saved, [15, 0, 15])
    assert trace["logical_coordinates"] == (0, 0, 0)
    assert trace["signal_max_error"] == 0
    assert trace["target_max_error"] == 0
    with pytest.raises(ValueError, match="identity"):
        p.generate_task(first, seed=33, task_id=1)
    with pytest.raises(ValueError, match="controls|identity"):
        replace(first, task_id=1)
    with pytest.raises(ValueError, match="tensors"):
        p.explain_generation(replace(saved, inputs=saved.inputs + 0.1), [0])


def test_class_count_raw_failure_rolls_back():
    rng = np.random.default_rng(0)
    before = snapshot_generator(rng)
    with pytest.raises(ValueError, match="limit"):
        p.sample_tabicl_class_count_record(10, rng=rng, raw_limits=p.RawDrawLimits(draws=1))
    assert snapshot_generator(rng) == before


@pytest.mark.parametrize("engine", ["PCG64", "PCG64DXSM", "Philox", "SFC64", "MT19937"])
def test_large_seed_fields_cannot_cross_entropy_word_boundaries(engine: str):
    first = p.TabICLAddressing(1 + 2**32, engine=engine).address(0, episode_seed=2)
    second = p.TabICLAddressing(1, engine=engine).address(0, episode_seed=1 + 2 * 2**32)
    for role in ("group", "subgroup", "class-count", "weight", "conversion"):
        assert snapshot_generator(first.rng(role)) != snapshot_generator(second.rng(role))


def test_request_decoder_never_dispatches_unrelated_recipe(monkeypatch: pytest.MonkeyPatch):
    import r0.modules.priors.lib.generate as generation
    from r0.modules.priors.lib.tabicl_fixed_output import tabicl_fixed_request_from_dict

    def fail(*args: Any, **kwargs: Any):
        raise AssertionError("fixed task decoder must not dispatch arbitrary recipes")

    payload = json.loads(json.dumps(asdict(request())))
    payload["task"] = {"version": "tabicl-addressed-mlp-r0-v1", "request": {}}
    monkeypatch.setattr(generation, "recipe_from_dict", fail)
    with pytest.raises(ValueError, match="fields|version"):
        tabicl_fixed_request_from_dict(payload, limits=p.CausalLimits())
    valid = json.loads(json.dumps(asdict(request())))
    assert tabicl_fixed_request_from_dict(valid, limits=p.CausalLimits()) == request()
