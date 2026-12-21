"""Audit the recoverable states without a CUDA runtime or access to a paid run."""

import sys
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

pytestmark = pytest.mark.usefixtures("architecture35_scripts")


def checker(monkeypatch: pytest.MonkeyPatch) -> Any:
    root = Path(__file__).parents[2] / "docs" / "verification" / "issue35"
    monkeypatch.setattr(sys, "path", [str(root), *sys.path])
    return import_module("continuation_recovery")


def test_probe_history_and_cursor_must_describe_the_same_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    audit = checker(monkeypatch)
    saved = [dict(step=0, scores={"binary": 0.5}), dict(step=1000, scores={"binary": 0.4})]
    events = [dict(row, elapsed=float(i)) for i, row in enumerate(saved)]
    assert audit.log_prefix(events, 1) == saved[:1]
    assert audit.log_prefix(events, 1000) == saved
    assert "elapsed" in events[0]


@pytest.mark.parametrize("damage", ["missing", "nan", "wrong_rate", "wrong_shape"])
def test_verify_every_momentum_buffer(monkeypatch: pytest.MonkeyPatch, damage: str) -> None:
    audit = checker(monkeypatch)
    p = torch.ones((2, 3))
    group = dict(params=[p], lr=0.0001)
    optimizer = SimpleNamespace(param_groups=[group], state={p: dict(momentum_buffer=p.clone())})
    assert audit.buffers(optimizer, 0.0001) == 1
    if damage == "missing":
        optimizer.state.clear()
    elif damage == "nan":
        optimizer.state[p]["momentum_buffer"][0, 0] = float("nan")
    elif damage == "wrong_shape":
        optimizer.state[p]["momentum_buffer"] = p.T
    else:
        group["lr"] = 0.0003
    with pytest.raises(ValueError, match="optimizer"):
        audit.buffers(optimizer, 0.0001)
