"""Categorical observations are a training-only intervention with an unchanged label budget."""

import json
import sys
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from r0.modules.episodes import CompactPredictorView, Feature

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts"))
nominal = import_module("mixture367.nominal")
scheduler = import_module("mixture367.mixture_schedule")
trainer = import_module("mixture367.tabicl_train")


def data(*, query: float = 1.0, reverse: bool = False) -> CompactPredictorView:
    x = np.arange(36.0)
    values = np.stack([x, x % 3, x % 2, x**2, x % 2], axis=1)
    values[32:, :4] = query
    features = tuple(Feature(str(i), "categorical" if i == 4 else "continuous") for i in range(5))
    tags = np.ones_like(values, dtype=np.uint8)
    tags[:, 4] = 3
    tags[0, :] = 0
    values[0, :] = 0.0
    return CompactPredictorView(
        "binary",
        features,
        values,
        tags,
        ("x", "y"),
        tuple(map(str, range(36))),
        32,
        ("a", "b") * 16 if not reverse else ("b", "a") * 16,
        ("a", "b"),
        "declared",
    )


def test_labels_and_query_features_cannot_change_observation_fit() -> None:
    original = data()
    changed = data(query=1e6, reverse=True)
    converted: set[bool] = set()
    for slot in range(32):
        a, b = nominal.observe(original, slot), nominal.observe(changed, slot)
        assert a.features == b.features
        assert a.strings == b.strings
        assert np.array_equal(a.values[:32], b.values[:32])
        assert np.array_equal(a.tags, b.tags)
        assert np.array_equal(a.tags == 0, original.tags == 0)
        assert a.row_ids == original.row_ids
        assert a.context_targets == original.context_targets
        assert b.context_targets == changed.context_targets
        assert (a.tags[:, :4] == 1).any()
        assert a.strings[:2] == original.strings
        assert np.array_equal(a.values[:, 4], original.values[:, 4])
        converted.add(a.features != original.features)
    assert converted == {False, True}


def test_discrete_levels_get_stable_distinct_tokens_and_an_unseen_code() -> None:
    x = np.array([1.0, 2.0, 3.0, 1.0, 1.0, 4.0, 5.0])
    codes, _ = nominal.categories(x, np.ones(len(x), dtype=bool), 4, np.random.default_rng(42))
    assert len(set(codes[:4])) == 3
    assert codes[0] == codes[3] == codes[4]
    assert codes[5] == codes[6]
    assert codes[5] not in codes[:4]
    assert nominal.categories(x, np.zeros(len(x), dtype=bool), 4, np.random.default_rng(42)) is None


@pytest.mark.parametrize("version", ["nominal-v1", "discrete-v1"])
def test_training_only_replay_and_refuse_changed_observation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, version: str
) -> None:
    actual: list[int] = []

    def pools(root: Path) -> Any:
        assert root == tmp_path
        return {
            arm: [
                dict(
                    arm=arm,
                    block=b,
                    identity=f"{arm}-{b}-{i}",
                    source_sha256=f"s-{arm}-{b}-{i}",
                    sha256=f"p-{arm}-{b}-{i}",
                )
                for b in (86, 94, 95)
                for i in range(100)
            ]
            for arm in scheduler.ARMS
        }, {}

    def inspect(root: Path, row: dict[str, Any], context: int) -> None:
        assert context == 32

    def read(root: Path, row: dict[str, Any], context: int, queries: int) -> Any:
        return data(), ("b", "a") * 2

    raw = nominal.apply

    def observe(view: CompactPredictorView, index: int, mode: str) -> CompactPredictorView:
        assert mode == version
        actual.append(index)
        return raw(view, index, mode)

    monkeypatch.setattr(scheduler, "read_pools", pools)
    monkeypatch.setattr(scheduler, "inspect", inspect)
    monkeypatch.setattr(trainer, "sample", read)
    monkeypatch.setattr(nominal, "apply", observe)
    spec = dict(
        mixture="native",
        task="shared",
        profile="cpu",
        seed=3,
        context=32,
        steps=2,
        queries=4,
        batch=4,
        lr=0.001,
        interval=1,
        validation=4,
        schedule_version=3,
    )
    policy = dict(spec, observation=version)
    with pytest.raises(ValueError, match="schedule v3"):
        scheduler.manifest(tmp_path, dict(policy, schedule_version=2))
    clean = scheduler.manifest(tmp_path, spec)
    plan = scheduler.manifest(tmp_path, policy)
    assert plan == dict(clean, observation=version)
    run = tmp_path / "run"
    trainer.run(tmp_path, run, policy, stop=1)
    assert json.loads((run / "schedule.json").read_bytes()) == plan
    with pytest.raises(ValueError, match="changed training"):
        trainer.run(tmp_path, run, spec, resume=True)
    restored = trainer.run(tmp_path, run, policy, resume=True)
    assert actual == list(range(8))
    direct = trainer.run(tmp_path, tmp_path / "full", policy)
    assert trainer.model.weight_fingerprint(restored) == trainer.model.weight_fingerprint(direct)


def test_discrete_policy_relabels_only_repeated_values_without_binning_continuous_data() -> None:
    raw = data()
    alternative = data(query=-4.5, reverse=True)
    converted: set[int] = set()
    for i in range(32):
        v = nominal.apply(raw, i, "discrete-v1")
        w = nominal.apply(alternative, i, "discrete-v1")
        assert v.strings == w.strings
        assert np.array_equal(v.values[:32], w.values[:32])
        assert v.features == w.features
        assert w.context_targets == alternative.context_targets
        assert v.context_targets == raw.context_targets
        assert np.array_equal(v.tags == 0, raw.tags == 0)
        assert v.strings[:2] == raw.strings
        for j in [0, 3, 4]:
            assert np.array_equal(raw.values[:, j], v.values[:, j])
            assert v.features[j] == raw.features[j]
        for j in (1, 2):
            if v.features[j].kind != "categorical":
                continue
            converted.add(j)
            x = raw.values[1:32, j]
            ids = v.values[1:32, j]
            assert np.array_equal(x[:, None] == x, ids[:, None] == ids)
            assert v.values[32, j] == v.values[1, j]
            assert w.values[32, j] not in ids
    assert converted == {1, 2}
    with pytest.raises(ValueError, match="observation"):
        nominal.apply(raw, 0, "arbitrary")
