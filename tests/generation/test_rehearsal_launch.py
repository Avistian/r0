"""A failed cloud invocation spends its full reservation. Never upload real panels."""

import json
import sys
from decimal import Decimal
from importlib import import_module
from pathlib import Path
from typing import Any

import pytest


@pytest.fixture
def budget(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", *sys.path])
    return import_module("rehearsal.budget")


def test_cap_contains_failures_cpu_memory_and_startup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, budget: Any
) -> None:
    monkeypatch.setattr(budget, "SEALED", {})
    packet = dict(stage="A", cursor=0, windows=1, cores=64, timeout=800, job="pilot")
    first = budget.reserve(tmp_path, packet)
    cost = Decimal(first["usd"])
    assert Decimal("0.00169") * (800 + 242) <= cost < 2
    assert first["resources"]["retries"] == 0
    assert first["resources"]["max_containers"] == 1
    assert first["resources"]["block_network"]
    with pytest.raises(ValueError, match="duplicate"):
        budget.reserve(tmp_path, packet)
    monkeypatch.setattr(budget, "LIMIT", cost)
    with pytest.raises(ValueError, match="cap"):
        budget.reserve(tmp_path, dict(packet, job="another"))
    path = tmp_path / budget.LEDGER
    assert json.loads(path.read_text()) == first
    path.write_text(json.dumps(dict(first, usd="0")) + "\n")
    with pytest.raises(ValueError, match="ledger"):
        budget.reserve(tmp_path, dict(packet, job="tamper"))


def test_rehearsal_limits_exclude_multiple_gpus_or_other_hosts(budget: Any) -> None:
    for k, s in ((65, 700), (True, 800), (62, 25000), (60, 120)):
        with pytest.raises(ValueError, match="resource"):
            budget.resources(k, s)


@pytest.fixture
def launch(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("rehearsal.launch")


def test_packet_keeps_workspace_and_development_readers_out(launch: Any) -> None:
    assert not any("outputs" in s for s in launch.PAYLOAD)
    assert ":(exclude)scripts/graph_supply/dev_worker.py" in launch.PAYLOAD
    assert ":(exclude)scripts/graph_supply/dev_panel.py" in launch.PAYLOAD


def test_mismatched_results_never_replace_local_file(launch: Any, tmp_path: Path) -> None:
    class Volume:
        def read_file(self, path: str) -> list[bytes]:
            return [b"bad"]

    f = tmp_path / "test.pt"
    f.write_bytes(b"old")
    with pytest.raises(ValueError, match="digest"):
        launch.fetch(Volume(), "A/stage-0.pt", "a" * 64, f)
    assert f.read_bytes() == b"old"


def test_repeated_wait_queries_do_not_submit_another_job(launch: Any) -> None:
    import time
    from types import SimpleNamespace
    from unittest.mock import Mock

    call = Mock()
    call.get.side_effect = [TimeoutError(), TimeoutError(), {"exit_code": 0}]
    channel = SimpleNamespace(get=Mock(return_value=None))
    assert launch.wait(call, channel, None, ConnectionError, time.monotonic() + 15) == {
        "exit_code": 0
    }
    assert call.get.call_count == 3
    call.spawn.assert_not_called()
