"""Extra training on the same table and query addresses with different support lengths."""

import sys
from importlib import import_module
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    scripts = Path(__file__).parents[2] / "scripts"
    monkeypatch.setattr(sys, "path", [str(scripts), *sys.path])
    return import_module("mixture367.context_training")


def test_a_second_pass_reuses_every_table_and_pairs_every_query(study: ModuleType) -> None:
    def draw(rows: list[dict[str, Any]], seed: int, policy: str) -> list[dict[str, Any]]:
        return study.draw(
            rows, policy, np.random.default_rng([36791, seed]), np.random.default_rng([36792, seed])
        )

    inputs = [dict(identity=f"table-{i}", class_order=[1, 0]) for i in range(64)]
    for seed in (36701, 36702):
        a = draw(inputs, seed, "fixed")
        b = draw(inputs, seed, "varied")
        assert a == draw(inputs, seed, "fixed")
        assert b == draw(inputs, seed, "varied")
        assert len(a) == len(b) == len(inputs)
        assert {r["identity"] for r in a} == {f"table-{i}" for i in range(64)}
        assert {r["window"] for r in a} == set(range(4))
        for control, longer in zip(a, b, strict=True):
            assert control == dict(longer, context_windows=1)
            assert control["class_order"] == [1, 0]
        lengths = [r["context_windows"] for r in b]
        for offset in range(0, 64, 16):
            chunk = lengths[offset : offset + 16]
            assert sorted(chunk[::4]) == [1, 1, 2, 4]
            assert all(chunk[i] == chunk[i - i % 4] for i in range(16))
    assert draw(inputs, 36701, "varied") != draw(inputs, 36702, "varied")
    assert inputs[0] == dict(identity="table-0", class_order=[1, 0])
    with pytest.raises(ValueError, match="policy"):
        draw(inputs, 36701, "guess")
    with pytest.raises(ValueError, match="complete"):
        draw(inputs[:15], 36701, "fixed")


def test_context_lengths_do_not_advance_the_table_draw(study: ModuleType) -> None:
    rows = [dict(identity=i) for i in range(64)]
    orders = np.random.default_rng(42)
    control = np.random.default_rng(42)
    lengths = np.random.default_rng(23)
    varied = study.draw(rows, "varied", orders, lengths)
    fixed = study.draw(rows, "fixed", control, lengths)
    assert [dict(r, context_windows=1) for r in varied] == fixed
    assert control.bit_generator.state == orders.bit_generator.state
    assert lengths.bit_generator.state != np.random.default_rng(23).bit_generator.state


@pytest.mark.parametrize("letter", ["a", "b"])
def test_extra_pass_binds_the_original_seed_and_checked_parameters(
    study: ModuleType, letter: str
) -> None:
    launch = import_module("mixture367.modal_reference")
    parent = launch.spec("v2-search-repeat-" + letter)
    base = {key: value for key, value in parent.items() if key != "segment_steps"}
    expected = {
        "a": "fc8b2557710faefad0c16648baee8ec2d3a52dbe912d1636c663cc00d0b3acdd",
        "b": "42973ea14da5aa79916658f7503d2aa376aa9e7cd6cb657cbf5252f2a4aa00d9",
    }[letter]
    for policy in ("fixed", "varied"):
        name = f"v2-context-{policy}-{letter}"
        spec = launch.spec(name)
        assert spec == dict(
            base,
            lr=0.0001,
            steps=2500,
            interval=250,
            context_policy=policy,
            initial_fingerprint=expected,
        )
        assert study.parent_spec(spec) == parent
        for change in (
            dict(lr=0.0002),
            dict(batch=8),
            dict(initial_fingerprint="e" * 64),
            dict(steps=4999),
            dict(graph_index="d" * 64),
            dict(context_policy="other"),
            dict(seed=36703),
            dict(queries=128),
            dict(steps=2500.0),
        ):
            with pytest.raises(ValueError, match="context"):
                study.parent_spec(dict(spec, **change))


def test_extra_pass_never_starts_from_random_or_unverified_weights(
    study: ModuleType, tmp_path: Path
) -> None:
    launch = import_module("mixture367.modal_reference")
    train = import_module("mixture367.tabicl_train")
    spec = launch.spec("v2-context-varied-a")
    with pytest.raises(ValueError, match="requires the selected"):
        train.run(tmp_path, tmp_path / "run", spec)
    with pytest.raises(ValueError, match="requires the selected"):
        train.run(tmp_path, tmp_path / "run", spec, initial=tmp_path, resume=True)
    with pytest.raises(ValueError, match="parent"):
        train.run(tmp_path, tmp_path / "run", spec, initial=tmp_path)
    changed = dict(spec, initial_fingerprint="9" * 64)
    with pytest.raises(ValueError, match="context training"):
        train.run(tmp_path, tmp_path / "run", changed, initial=tmp_path)
    with pytest.raises(ValueError, match="context training"):
        train.run(
            tmp_path,
            tmp_path / "run",
            dict(
                launch.spec("v2-search-repeat-a"), initial_fingerprint=spec["initial_fingerprint"]
            ),
        )
    assert not (tmp_path / "run").exists()
