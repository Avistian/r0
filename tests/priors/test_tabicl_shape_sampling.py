"""Independent endpoint/order oracles for pinned shape laws and scoped addresses."""

import json
from dataclasses import asdict, replace
from typing import Any

import numpy as np
import pytest

from r0.modules.priors.lib.generator_snapshot import snapshot_generator
from r0.modules.priors.lib.raw_draw_capture import RawDrawLedger
from r0.modules.priors.lib.tabicl_addressing import TabICLAddressing
from r0.modules.priors.lib.tabicl_shape_decoding import tabicl_shape_from_dict
from r0.modules.priors.lib.tabicl_shape_options import TabICLShapeOptions
from r0.modules.priors.lib.tabicl_shape_sampling import (
    adjusted_feature_cap,
    feature_value,
    sample_tabicl_shape,
    sequence_values,
    tabicl_shape_rng,
)


@pytest.mark.parametrize(
    ("rows", "cap"),
    [
        (10240, 100),
        (10241, 80),
        (20000, 80),
        (20001, 60),
        (30000, 60),
        (30001, 40),
        (40000, 40),
        (40001, 30),
        (50000, 30),
        (50001, 20),
        (60000, 20),
        (60001, 15),
        (65000, 15),
        (65001, 10),
    ],
)
def test_source_feature_cap_thresholds(rows: int, cap: int):
    assert adjusted_feature_cap(rows, 100) == cap
    assert adjusted_feature_cap(rows, 5) == (10 if rows > 65000 else 5)


@pytest.mark.parametrize("engine", ["PCG64", "PCG64DXSM", "Philox", "SFC64", "MT19937"])
@pytest.mark.parametrize("grouped", [False, True])
def test_owner_tails_and_independent_stream_oracle(engine: str, grouped: bool):
    policy = TabICLAddressing(
        41, logical_batch_size=7, group_size=3, subgroup_size=2, engine=engine
    )
    options = TabICLShapeOptions(min_seq_len=32, max_seq_len=128, seq_len_per_gp=grouped)
    sampled = [sample_tabicl_shape(options, policy.address(i, episode_seed=33)) for i in range(8)]
    assert sampled[0].sequence == sampled[2].sequence
    assert sampled[0].subgroup == sampled[1].subgroup
    assert sampled[0].subgroup.initial != sampled[2].subgroup.initial
    assert (sampled[0].sequence == sampled[3].sequence) is (not grouped)
    assert sampled[6].sequence.initial != sampled[7].sequence.initial
    for i, result in enumerate(sampled):
        batch, group, subgroup = result.address.coordinates
        owner = (batch, group) if grouped else (batch,)
        entropy = [0x53485045, 1, 0, len(owner)]
        for value in (41, 33, *owner):
            entropy.extend((value & 0xFFFFFFFF, value >> 32))
        oracle = np.random.Generator(getattr(np.random, engine)(np.random.SeedSequence(entropy)))
        rows = 32 + int(oracle.integers(96))
        context = int(rows * (0.1 + 0.8 * oracle.random()))
        assert (result.rows, result.context_rows, result.max_features) == (rows, context, 100)
        assert result.sequence.final == snapshot_generator(oracle)
        entropy = [0x53485045, 1, 1, 3]
        for value in (41, 33, batch, group, subgroup):
            entropy.extend((value & 0xFFFFFFFF, value >> 32))
        oracle = np.random.Generator(getattr(np.random, engine)(np.random.SeedSequence(entropy)))
        assert result.features == round(2 + 98 * oracle.random())
        assert result.subgroup.final == snapshot_generator(oracle)
        assert sample_tabicl_shape(options, policy.address(i, episode_seed=33)) == result
    assert [
        sample_tabicl_shape(options, policy.address(i, episode_seed=33)) for i in reversed(range(8))
    ] == list(reversed(sampled))
    for role in ("sequence", "features"):
        first = TabICLAddressing(1 + 2**32, engine=engine).address(0, episode_seed=2)
        second = TabICLAddressing(1, engine=engine).address(0, episode_seed=1 + 2 * 2**32)
        assert snapshot_generator(tabicl_shape_rng(options, first, role)) != snapshot_generator(
            tabicl_shape_rng(options, second, role)
        )


def scripted(monkeypatch: pytest.MonkeyPatch, values: list[float]):
    import r0.modules.priors.lib.tabicl_shape_sampling as module

    pending = iter(values)
    calls: list[tuple[str, int | None]] = []

    def draw(ledger: Any, rng: Any, role: str, high: int | None = None):
        calls.append((role, high))
        return next(pending)

    monkeypatch.setattr(module, "_draw", draw)
    return calls


@pytest.mark.parametrize(
    ("p", "expected", "role"),
    [
        (0.0, 200, "replay-small-integer"),
        (0.049999, 200, "replay-small-integer"),
        (0.05, 1000, "replay-medium-log-u"),
        (0.299999, 1000, "replay-medium-log-u"),
        (0.3, 16, None),
        (0.99999, 16, None),
    ],
)
def test_replay_small_thresholds_and_discarded_base_draw(
    monkeypatch: pytest.MonkeyPatch, p: float, expected: int, role: str | None
):
    draws = [0, p] + ([0] if role else []) + [0]
    calls = scripted(monkeypatch, draws)
    result = sequence_values(
        TabICLShapeOptions(min_seq_len=16, max_seq_len=32, replay_small=True),
        np.random.default_rng(0),
        RawDrawLedger(),
    )
    # exp(log(1000)) rounds just below 1000 on some NumPy platforms; source int truncates.
    wanted = int(np.exp(np.log(1000))) if role == "replay-medium-log-u" else expected
    assert result[0] == wanted
    assert result[1] == int(wanted * 0.1)
    assert calls[0] == ("base-rows-integer", 16)
    assert calls[1] == ("replay-selector", None)
    assert [name for name, _ in calls[2:-1]] == ([role] if role else [])
    assert calls[-1] == ("train-fraction", None)


def test_fixed_rows_bypass_replay_even_when_requested(monkeypatch: pytest.MonkeyPatch):
    calls = scripted(monkeypatch, [0.75])
    result = sequence_values(
        TabICLShapeOptions(
            max_seq_len=64, replay_small=True, min_train_size=0.5, max_train_size=0.5
        ),
        np.random.default_rng(0),
        RawDrawLedger(),
    )
    assert result == (64, 32, 64, 32, 100)
    assert calls == [("train-fraction", None)]


@pytest.mark.parametrize(("offset", "train", "expected"), [(0, 0, (16, 2)), (15, 5, (31, 7))])
def test_integer_endpoints(
    monkeypatch: pytest.MonkeyPatch, offset: int, train: int, expected: tuple[int, int]
):
    calls = scripted(monkeypatch, [offset, train])
    result = sequence_values(
        TabICLShapeOptions(min_seq_len=16, max_seq_len=32, min_train_size=2, max_train_size=8),
        np.random.default_rng(0),
        RawDrawLedger(),
    )
    assert result[:2] == expected
    assert calls == [("base-rows-integer", 16), ("train-integer", 6)]


@pytest.mark.parametrize(
    ("u", "wanted"),
    [(0.0, 2), (0.125, 2), (0.375, 4), (0.625, 4), (0.875, 6), (np.nextafter(1.0, 0.0), 6)],
)
def test_feature_uniform_endpoint_mass_and_ties_even(
    monkeypatch: pytest.MonkeyPatch, u: float, wanted: int
):
    scripted(monkeypatch, [u])
    assert (
        feature_value(
            TabICLShapeOptions(min_features=2, max_features=6),
            6,
            np.random.default_rng(0),
            RawDrawLedger(),
        )
        == wanted
    )


def test_equal_uniform_features_still_draw_but_log_equal_rejects(monkeypatch: pytest.MonkeyPatch):
    calls = scripted(monkeypatch, [0.9])
    options = TabICLShapeOptions(min_features=4, max_features=4)
    assert feature_value(options, 4, np.random.default_rng(0), RawDrawLedger()) == 4
    assert calls == [("feature-uniform-u", None)]
    with pytest.raises(ValueError, match="interval"):
        feature_value(
            replace(options, log_n_features=True), 4, np.random.default_rng(0), RawDrawLedger()
        )


def test_cap_before_rounding_and_invalid_carrier_is_not_repaired():
    address = TabICLAddressing(0).address(0, episode_seed=33)
    options = TabICLShapeOptions(
        max_seq_len=10241,
        seq_len_per_gp=True,
        seq_lens_multiple_of=1024,
        min_train_size=0.5,
        max_train_size=0.5,
    )
    result = sample_tabicl_shape(options, address)
    assert result.sequence.unrounded_rows == 10241
    assert result.rows == 10240
    assert result.max_features == 80
    assert sample_tabicl_shape(replace(options, seq_len_per_gp=False), address).max_features == 100
    for rows, low, high, k, wanted in [
        (16, 0.5, 0.5, 32, (0, 0)),
        (63, 62, 63, 64, (64, 64)),
        (80, 0.5, 0.5, 32, (64, 32)),
        (112, 0.5, 0.5, 32, (128, 64)),
    ]:
        result = sample_tabicl_shape(
            TabICLShapeOptions(
                max_seq_len=rows, min_train_size=low, max_train_size=high, seq_lens_multiple_of=k
            ),
            address,
        )
        assert (result.rows, result.context_rows) == wanted
        if wanted[0] == 0 or wanted[0] == wanted[1]:
            result.validate_replay()
            assert tabicl_shape_from_dict(json.loads(json.dumps(asdict(result)))) == result
            with pytest.raises(ValueError, match="sizes"):
                result.carrier_task()
    with pytest.raises(ValueError, match="interval"):
        sample_tabicl_shape(
            TabICLShapeOptions(
                min_features=20, max_features=100, max_seq_len=65001, seq_len_per_gp=True
            ),
            address,
        )


@pytest.mark.parametrize("engine", ["PCG64", "PCG64DXSM", "Philox", "SFC64", "MT19937"])
def test_log_laws_replay_and_archive_mutation(engine: str):
    options = TabICLShapeOptions(
        min_seq_len=16, max_seq_len=1024, log_seq_len=True, log_n_features=True
    )
    address = TabICLAddressing(23, engine=engine).address(0, episode_seed=33)
    result = sample_tabicl_shape(options, address)
    rng = tabicl_shape_rng(options, address, "sequence")
    expected = int(np.exp(np.log(16) + rng.random() * (np.log(1024) - np.log(16))))
    context = int(expected * (0.1 + 0.8 * rng.random()))
    assert (result.rows, result.context_rows) == (expected, context)
    rng = tabicl_shape_rng(options, address, "features")
    assert result.features == int(np.exp(np.log(2) + rng.random() * (np.log(100) - np.log(2))))
    payload = json.loads(json.dumps(asdict(result)))
    assert tabicl_shape_from_dict(payload) == result
    task = result.carrier_task(split=4)
    assert (task.rows, task.features, task.context_rows, task.split) == (
        result.rows,
        result.features,
        result.context_rows,
        4,
    )
    for key in ("rows", "context_rows", "max_features"):
        mutated = json.loads(json.dumps(payload))
        mutated["sequence"][key] += 1
        with pytest.raises(ValueError, match="replay"):
            tabicl_shape_from_dict(mutated)
    with pytest.raises(ValueError, match="replay"):
        replace(result, subgroup=replace(result.subgroup, features=result.features + 1))


@pytest.mark.parametrize(
    ("engine", "seeds"),
    [
        ("PCG64", (71, 0, 3)),
        ("PCG64DXSM", (14, 2, 0)),
        ("Philox", (0, 2, 1)),
        ("SFC64", (29, 3, 0)),
        ("MT19937", (7, 9, 0)),
    ],
)
def test_recorded_replay_small_branches_and_stream_endpoints(
    engine: str, seeds: tuple[int, int, int]
):
    options = TabICLShapeOptions(min_seq_len=16, max_seq_len=32, replay_small=True)
    for branch, seed in zip(("small", "medium", "base"), seeds, strict=True):
        address = TabICLAddressing(seed, engine=engine).address(0, episode_seed=33)
        result = sample_tabicl_shape(options, address)
        rng = tabicl_shape_rng(options, address, "sequence")
        rows = 16 + int(rng.integers(16))
        p = rng.random()
        actual_branch = "small" if p < 0.05 else "medium" if p < 0.3 else "base"
        assert actual_branch == branch
        if branch == "small":
            rows = 200 + int(rng.integers(800))
        elif branch == "medium":
            rows = int(np.exp(np.log(1000) + rng.random() * (np.log(10000) - np.log(1000))))
        context = int(rows * (0.1 + rng.random() * 0.8))
        assert (result.rows, result.context_rows) == (rows, context)
        assert result.sequence.final == snapshot_generator(rng)
        assert result.sequence.raw[0].role == "base-rows-integer"
        assert result.sequence.raw[1].role == "replay-selector"
        assert len(result.sequence.raw) == (3 if branch == "base" else 4)
        assert tabicl_shape_from_dict(json.loads(json.dumps(asdict(result)))) == result
