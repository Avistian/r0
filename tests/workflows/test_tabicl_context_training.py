"""Extra training on the same table and query addresses with different support lengths."""

import sys
from importlib import import_module
from pathlib import Path
from types import ModuleType

import pytest


@pytest.fixture
def study(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    scripts = Path(__file__).parents[2] / "scripts"
    monkeypatch.setattr(sys, "path", [str(scripts), *sys.path])
    return import_module("mixture367.context_training")


def test_a_second_pass_reuses_every_table_and_pairs_every_query(study: ModuleType) -> None:
    inputs = [dict(identity=f"table-{i}", class_order=[1, 0]) for i in range(64)]
    for seed in (36701, 36702):
        a = study.draw(inputs, seed, "fixed")
        b = study.draw(inputs, seed, "varied")
        assert a == study.draw(inputs, seed, "fixed")
        assert b == study.draw(inputs, seed, "varied")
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
    assert study.draw(inputs, 36701, "varied") != study.draw(inputs, 36702, "varied")
    assert inputs[0] == dict(identity="table-0", class_order=[1, 0])
    with pytest.raises(ValueError, match="policy"):
        study.draw(inputs, 36701, "guess")
    with pytest.raises(ValueError, match="complete"):
        study.draw(inputs[:15], 36701, "fixed")
