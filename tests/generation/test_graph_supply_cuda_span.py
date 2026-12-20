"""Report model-stream intervals independently from input wait and model FLOPs."""

import sys
from importlib import import_module
from typing import Any

import pytest
import torch


@pytest.fixture
def modules(monkeypatch: pytest.MonkeyPatch) -> tuple[Any, Any]:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("graph_supply.step_training"), import_module("graph_supply_audit.clocks")


@pytest.mark.parametrize("full", [True, False])
def test_record_before_training_and_read_after_the_existing_barrier(
    modules: tuple[Any, Any], monkeypatch: pytest.MonkeyPatch, full: bool
) -> None:
    step, _ = modules
    log: list[str] = []
    device = torch.device("cuda:1")

    class Stream:
        def synchronize(self) -> None:
            log.append("stream")

    stream = Stream()

    class Event:
        def __init__(self, *, enable_timing: bool):
            assert enable_timing

        def record(self, target: Stream) -> None:
            assert target is stream
            log.append("mark")

        def elapsed_time(self, other: object) -> float:
            assert isinstance(other, Event)
            assert other is not self
            log.append("read")
            return 82.75

    def current(target: torch.device) -> Stream:
        assert target == device
        return stream

    def synchronize(target: torch.device) -> None:
        assert target == device
        log.append("device")

    monkeypatch.setattr(torch.cuda, "current_stream", current)
    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(torch.cuda, "synchronize", synchronize)
    with step.interval(torch.device("cpu")) as absent:
        assert not log
    assert absent == {}
    with step.interval(device, device_sync=full) as recorded:
        log.append("update")
    assert log == ["mark", "update", "mark", "device" if full else "stream", "read"]
    assert recorded["cuda_span_s"] == pytest.approx(0.08275)


def test_device_span_is_weighted_by_actual_wall_and_never_derived_from_wait(
    modules: tuple[Any, Any],
) -> None:
    _, audit = modules
    a = dict(train_s=0.2, cuda_span_s=0.1, wait_s=0.0)
    b = dict(train_s=1.8, cuda_span_s=1.72, wait_s=0.0)
    assert audit.device_span([a, b], 2.0) == dict(
        cuda_span_s=pytest.approx(1.82), cuda_span_pct=pytest.approx(91), span_at_least_90=True
    )
    assert audit.device_span([a], 1.0)["span_at_least_90"] is False
    assert audit.device_span([{"train_s": 0.95, "wait_s": 0.05}], 1.0) == {}
    for wrong in ({"train_s": 0.0}, dict(a, cuda_span_s=float("nan")), dict(a, cuda_span_s=0.23)):
        with pytest.raises(ValueError, match="CUDA"):
            audit.device_span([a, wrong], 2.0)
    with pytest.raises(ValueError, match="CUDA"):
        audit.device_span([{"train_s": 1.0}], 1.0, required=True)
    with pytest.raises(ValueError, match="CUDA"):
        audit.device_span([a, b], 1.5)
