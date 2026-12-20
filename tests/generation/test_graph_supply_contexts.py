"""Audit only labeled synthetic contexts, tied to the exact delivered batch."""

import sys
from importlib import import_module
from typing import Any

import numpy as np
import pytest


@pytest.fixture
def modules(monkeypatch: pytest.MonkeyPatch) -> tuple[Any, Any, Any]:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return (
        import_module("graph_supply_audit.contexts"),
        import_module("graph_supply.variable"),
        import_module("graph_supply.source"),
    )


def test_reconstruct_original_order_and_drop_query_rows_after_verifying_all_bytes(
    modules: tuple[Any, Any, Any],
) -> None:
    audit, variable, source = modules
    case = audit.soak.cycle("C128M6", 2, 96).cases[0]
    slots = tuple(i for i in range(200) if case.role(i)[2] == "rare")[:2][::-1]
    g = variable.Group(128, 2, slots)
    values = np.arange(128 * 2, dtype=np.float32).reshape(128, 2)
    y = np.arange(128, dtype=np.int64) % 2
    raw = {s: values + s for s in slots}
    packed = {s: source.prepare(x, y, (0, 0), 2, 96) for s, x in raw.items()}
    recorded = {
        s: dict(
            slot=s,
            group="typed",
            rows=128,
            classes=2,
            balance="rare",
            eligible="rare",
            address=3000 + s,
        )
        for s in slots
    }
    recorded[slots[0]].update(part=1, origin=3000 + slots[1])
    delivered = tuple(
        dict(recorded[s], location=packed[s].location, scale=packed[s].scale) for s in slots
    )
    batch = audit.Batch(
        *[
            np.stack([getattr(packed[s], name) for s in slots])
            for name in ("values", "support", "labels")
        ],
        delivered,
    )
    expected = audit.input_replay.digest(batch)
    order: list[int] = []

    class Source:
        def __call__(self, job: Any, *, width: int) -> tuple[Any, dict[str, str]]:
            order.append(job.slot)
            assert width == 2
            assert hasattr(job, "part") == (job.slot == slots[0])
            return source.prepare(raw[job.slot], y, (0, 0), 2, 96), dict(status="accepted")

        def close(self) -> None:
            pass

    original = source.prepare
    contexts = audit.rebuild(case, g, recorded, expected, producer=Source)
    assert source.prepare is original
    assert tuple(order) == slots[::-1]
    assert set(contexts) == {"values", "targets", "levels", "slots", "classes"}
    assert tuple(contexts["slots"]) == slots
    assert contexts["values"].shape == (2, 96, 2)
    assert np.array_equal(contexts["values"][0], raw[slots[0]][:96])
    assert np.array_equal(contexts["targets"][1], y[:96])
    y[-1] = 1 - y[-1]
    with pytest.raises(ValueError, match="digest"):
        audit.rebuild(case, g, recorded, expected, producer=Source)
    assert source.prepare is original
