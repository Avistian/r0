"""Audit partial runs independently of completed performance summaries."""

import sys
from importlib import import_module
from typing import Any

import pytest


@pytest.fixture
def audit(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("graph_supply_audit.rejected")


def test_a_partial_run_cannot_be_priced_or_claim_a_complete_schedule(audit: Any) -> None:
    updates = [dict(gid=2, count=2, slots=[3, 5]), dict(gid=1, count=3, slots=[0, 1, 2])]
    groups: dict[str, Any] = dict(
        update=updates,
        buffer=[dict(gid=i) for i in [2, 1, 0]],
        live=[dict(status="failed")],
        case=[dict(count=6)],
    )
    assert audit.partial(groups) == (2, 5, 0)
    groups["live"][0]["status"] = "complete"
    with pytest.raises(ValueError, match="partial"):
        audit.partial(groups)
    groups["live"][0]["status"] = "failed"
    for slots in [[0, 3, 1], [1, 2], [1, 2, 6]]:
        updates[1]["slots"] = slots
        with pytest.raises(ValueError, match="partial"):
            audit.partial(groups)


def test_control_requires_both_replays_and_keeps_unfinished_probes(audit: Any) -> None:
    m = import_module("graph_supply.capability")
    aa = [
        dict(address=10, test=0, disposition="accepted", digest="a" * 64),
        dict(address=5, test=0, disposition="target_copy", digest=None),
    ]
    events = [*aa, *(dict(r, test=1) for r in reversed(aa))]
    controls = [
        dict(
            mode=mode,
            config=c,
            status="complete",
            capability="AVX512" if mode == "native" else "AVX2",
            events=events,
        )
        for mode, c in m.protocols("AVX512").items()
    ]
    assert audit.controls(controls, "AVX512", [10, 5])["native"] == aa
    with pytest.raises(ValueError, match="protocol"):
        audit.controls(controls[:2], "AVX512", [10, 5])
    controls[1]["capability"] = "AVX512"
    with pytest.raises(ValueError, match="capability"):
        audit.controls(controls, "AVX512", [10, 5])
    controls[1] = dict(
        mode="aten", config=m.protocols("AVX512")["aten"], status="timeout", reason="too slow"
    )
    assert audit.controls(controls, "AVX512", [10, 5])["aten"] is None
    events[-1]["digest"] = "b" * 64
    with pytest.raises(ValueError, match="repeat"):
        audit.controls(controls, "AVX512", [10, 5])
