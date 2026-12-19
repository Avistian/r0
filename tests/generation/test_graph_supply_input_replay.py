"""An address or identical metadata is insufficient for an exact episode replay."""

import sys
from dataclasses import replace
from importlib import import_module
from typing import Any

import numpy as np
import pytest


@pytest.fixture
def replay(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("graph_supply.input_replay")


def _batch() -> Any:
    pool = import_module("graph_supply.variable_pool")
    return pool.Batch(
        np.zeros((2, 64, 3), dtype=np.float32),
        np.zeros((2, 48), dtype=np.int64),
        np.ones((2, 16), dtype=np.int64),
        tuple(dict(slot=i, address=100 + i, classes=2, location=0.0, scale=1.0) for i in range(2)),
    )


@pytest.mark.parametrize(
    "field", ["values", "support", "labels", "slot", "classes", "address", "location", "scale"]
)
def test_verify_before_copy_catches_single_input_change(replay: Any, field: str) -> None:
    batch = _batch()
    expected = replay.digest(batch)
    assert len(expected) == 64
    assert replay.digest(batch.copy(), expected=expected) == expected
    if field in ("values", "labels", "support"):
        getattr(batch, field).view(np.uint8).flat[-1] ^= 1
    else:
        batch.records[1][field] += 1
    with pytest.raises(ValueError, match="input digest"):
        replay.digest(batch, expected=expected)


def test_manifest_keeps_order_and_refuses_impossible_orders(replay: Any) -> None:
    pool = import_module("graph_supply.variable_pool")
    case = replace(pool.configuration("ramC"), count=400, pages=2)
    groups = case.series()
    updates = [
        dict(section="update", gid=i, slots=list(g.slots), input_sha256=f"{i:064x}")
        for i, g in enumerate(groups)
    ]
    assert len(updates) > 2
    updates[0], updates[1] = updates[1], updates[0]
    plan = replay.Schedule(case, updates)
    assert tuple(plan.order) == tuple(r["gid"] for r in updates)
    assert plan.expected(1) == updates[0]["input_sha256"]
    assert plan.grants == ()
    for change in (
        updates[1:],
        [updates[1], *updates[1:]],
        list(reversed(updates)),
        [dict(updates[0], slots=[]), *updates[1:]],
        [dict(updates[0], input_sha256="X" * 64), *updates[1:]],
        [dict(updates[0], input_sha256=None), *updates[1:]],
    ):
        with pytest.raises(ValueError, match="replay"):
            replay.Schedule(case, change)
