"""Notebook supervision survives a transient ledger visibility gap."""

import json
import os
import signal
import subprocess
from pathlib import Path
from typing import Any

import pytest

from r0.modules.cli import train_document


@pytest.mark.parametrize("failure", ["transient", "persistent", "permission", "settlement"])
def test_budget_read_disappears_while_real_worker_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    config = tmp_path / "train.json"
    config.write_text(
        json.dumps(
            {
                "version": 1,
                "mode": "train",
                "training": {
                    "max_steps": 512 if failure == "persistent" else 8,
                    "max_wall_seconds": 60,
                    "tracking": "disabled",
                },
            }
        )
    )
    out = tmp_path / "run"
    original_read = Path.read_text
    original_popen = subprocess.Popen
    processes: list[subprocess.Popen[str]] = []
    injected = False
    identity = ""
    report_seen = False

    def launch(*args: Any, **kwargs: Any) -> subprocess.Popen[str]:
        process = original_popen(*args, **kwargs)
        processes.append(process)
        return process

    def read(path: Path, *args: Any, **kwargs: Any) -> str:
        nonlocal injected, identity, report_seen
        value = original_read(path, *args, **kwargs)
        if path == out / "report.json" and processes and processes[0].poll() is not None:
            report_seen = True
        if path == out / "budget.json" and (
            not injected or failure in {"persistent", "settlement"}
        ):
            ledger = json.loads(value)
            active = ledger["active_since"] is not None
            finished = report_seen
            if (failure == "settlement" and finished) or (failure != "settlement" and active):
                injected = True
                identity = ledger["identity"]
                if failure == "permission":
                    raise PermissionError("injected budget read failure")
                raise FileNotFoundError(path)
        return value

    monkeypatch.setattr(subprocess, "Popen", launch)
    monkeypatch.setattr(Path, "read_text", read)
    try:
        if failure == "permission":
            report = train_document(config, out)
            assert report["status"] == "FAIL"
            assert "injected budget" in report["reason"]
            assert report["supervision"]["accounting_status"] == "SETTLED"
            assert report["budget"]["seconds"] >= report["supervision"]["seconds"]
            assert json.loads((out / "report.json").read_text())["status"] == "FAIL"
            assert injected
            assert len(processes) == 1
            assert processes[0].poll() is not None
            return
        report = train_document(config, out)
        assert injected
        if failure == "settlement":
            assert report["status"] == "FAIL"
            assert report["supervision"]["returncode"] == 0
            assert report["supervision"]["accounting_status"] == "UNRESOLVED"
            assert "budget" not in report
            assert report["worker_budget_snapshot"]["updates"] == 8
            assert json.loads(original_read(out / "budget.json"))["identity"] == identity
            assert json.loads((out / "report.json").read_text())["status"] == "FAIL"
            return
        assert report["supervision"]["budget_read_misses"] >= 1
        if failure == "persistent":
            assert report["status"] == "INCOMPLETE"
            assert report["reason"] in {
                "budget heartbeat lease expired",
                "budget ledger unavailable",
            }
            assert len(processes) == 1
            assert processes[0].poll() == -signal.SIGKILL
            retained = json.loads(original_read(out / "budget.json"))
            assert retained["identity"] == identity
            assert 0 < retained["updates"] < 512
            assert report["supervision"]["accounting_status"] == "UNRESOLVED"
            return
        assert report["status"] == "PASS"
        assert report["steps"] == report["budget"]["updates"] == 8
        assert report["budget"]["seconds"] >= report["supervision"]["seconds"]
        assert report["supervision"]["returncode"] == 0
        assert len(processes) == 1
        assert processes[0].poll() == 0
    finally:
        for process in processes:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
