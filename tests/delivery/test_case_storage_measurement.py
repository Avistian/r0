"""Storage evidence survives both case and recovery import failures."""

import json
import platform
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from r0.modules.delivery import run_delivery_experiment


@pytest.mark.parametrize("setup_seconds", [0.0, 0.25])
def test_supervision_measures_case_files_separately_from_task_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, setup_seconds: float
) -> None:
    # Control setup time and a failed worker through public stdlib I/O seams.
    # A slow setup skips the 1/6-second pilot but still permits recovery.
    clock = [100.0]

    def monotonic() -> float:
        clock[0] += 0.001
        return clock[0]

    def git_output(command: list[str], **_kwargs: Any) -> str:
        assert command[0] == "git"
        if command[1] == "diff":
            clock[0] += setup_seconds
        return "fixture-revision\n" if command[1] == "rev-parse" else ""

    def failed_worker(command: list[str], **_kwargs: Any) -> Any:
        assert command[1:3] == ["-m", "r0.modules.delivery.lib.worker"]
        # A retained checkpoint is case storage, even without TaskStore events.
        (Path(command[-1]) / "checkpoint.pt").write_bytes(b"retained-checkpoint")
        return SimpleNamespace(returncode=1, poll=lambda: 1, wait=lambda: 1)

    monkeypatch.setattr(platform, "platform", lambda: "fixture-platform")
    monkeypatch.setattr(time, "monotonic", monotonic)
    monkeypatch.setattr(subprocess, "check_output", git_output)
    monkeypatch.setattr(subprocess, "Popen", failed_worker)
    packet = tmp_path / "packet"
    report = run_delivery_experiment(packet, max_seconds=1, repetitions=1)
    attempts = report["attempts"]
    assert attempts
    first = attempts[0]
    document = json.loads((packet / first["path"] / "input.json").read_text())
    assert document["action"] == ("case" if setup_seconds == 0 else "recovery")
    for attempt in attempts:
        folder = packet / attempt["path"]
        action = json.loads((folder / "input.json").read_text())["action"]
        assert attempt["peak_case_storage_bytes"] >= (
            (folder / "input.json").stat().st_size + (folder / "checkpoint.pt").stat().st_size
        )
        assert attempt["peak_storage_bytes"] >= attempt["peak_case_storage_bytes"]
        if action == "case":
            assert attempt["report"]["peak_storage_bytes"] == 0
            assert (
                attempt["report"]["peak_case_storage_bytes"] == attempt["peak_case_storage_bytes"]
            )
        else:
            assert action == "recovery"
            assert "report" not in attempt
    assert report["status"] == "INCOMPLETE"
