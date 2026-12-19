"""An addressed CPU recovery trial is a separate control from the A100 rates."""

import sys
from dataclasses import replace
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np
import pytest


@pytest.fixture
def cpu(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("graph_supply_audit.cpu_follow")


def test_retention_rejects_changed_normalization_or_order_before_model_use(
    cpu: Any, tmp_path: Path
) -> None:
    segment = cpu.relay_replay.triple()
    assert [s.seed for s in segment] == [36752, 36753, 36754]
    assert cpu.relay.Series(segment).total == 6000
    g = import_module("graph_supply.variable").Group(64, 5, (3, 4))
    records = tuple(
        dict(slot=i, address=i + 12, classes=0, location=1.0, scale=2.0) for i in g.slots
    )
    raw = cpu.transport.Batch(
        np.zeros((2, 64, 5), np.float32),
        np.ones((2, 48), np.float32),
        np.ones((2, 16), np.float32),
        records,
    )
    cpu.relay_replay.retain(tmp_path, 0, raw)
    mark = cpu.input_replay.digest(raw)
    path = tmp_path / "batch-0.npz"
    data = cpu.tensors(path, g, mark)
    assert not data.labels.count_nonzero()
    parts = list(cpu.slices(data, target=1))
    assert [(len(t.values), end) for t, _, end in parts] == [(1, False), (1, True)]
    with pytest.raises(ValueError, match="wrong source slots"):
        cpu.tensors(path, replace(g, slots=(4, 3)), mark)
    records[0]["location"] = 0.0
    with pytest.raises(ValueError, match="digest"):
        cpu.tensors(path, g, cpu.input_replay.digest(raw))
