"""Explicit attempt caps survive slow preparation without shrinking the workload."""

import json
import platform
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from r0.modules.delivery import run_delivery_experiment

CAPS = {"pilot": 400.0, "comparison": 100.0, "recovery": 120.0, "overhead": 20.0}
TOTAL = 11 * 400 + 7 * 100 + 120 + 20


def simulated_workers(
    monkeypatch: pytest.MonkeyPatch, *, setup: float = 0.0, near_caps: bool = False
) -> list[dict[str, Any]]:
    clock = [100.0]
    documents: list[dict[str, Any]] = []

    def monotonic() -> float:
        clock[0] += 0.001
        return clock[0]

    def git(command: list[str], **_kwargs: Any) -> str:
        assert command[0] == "git"
        if command[1] == "diff":
            clock[0] += setup
        return "fixture\n" if command[1] == "rev-parse" else ""

    def worker(command: list[str], **_kwargs: Any) -> Any:
        assert command[1:3] == ["-m", "r0.modules.delivery.lib.worker"]
        document = json.loads(Path(command[-2]).read_text())
        phase = Path(command[-1]).name.split("-")[1]
        documents.append({"phase": phase, "input": document})
        clock[0] += (
            CAPS[phase] - 0.01
            if near_caps
            else {"pilot": 300.0, "comparison": 20.0, "recovery": 10.0}[phase]
        )
        return SimpleNamespace(returncode=0, poll=lambda: 0, wait=lambda: 0)

    monkeypatch.setattr(time, "monotonic", monotonic)
    monkeypatch.setattr(platform, "platform", lambda: "fixture")
    monkeypatch.setattr(subprocess, "check_output", git)
    monkeypatch.setattr(subprocess, "Popen", worker)
    monkeypatch.setattr("os.cpu_count", lambda: 4)
    return documents


def test_slow_pilots_keep_full_comparison_and_recovery_caps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    documents = simulated_workers(monkeypatch)
    report = run_delivery_experiment(
        tmp_path / "packet", max_seconds=TOTAL, repetitions=1, attempt_budgets=CAPS
    )
    assert len(report["attempts"]) == 19
    assert [r["phase"] for r in report["attempts"]].count("pilot") == 11
    assert [r["phase"] for r in report["attempts"]].count("comparison") == 7
    assert [r["phase"] for r in report["attempts"]].count("recovery") == 1
    for attempt, row in zip(report["attempts"], documents, strict=True):
        assert attempt["reserved_seconds"] == CAPS[attempt["phase"]]
        assert row["input"]["training"]["max_wall_seconds"] == CAPS[attempt["phase"]]
        assert row["input"]["manifest"] == documents[0]["input"]["manifest"]
        if attempt["phase"] == "comparison":
            assert row["input"]["delivery"]["passes"] == 4
    assert report["attempt_budgets"] == CAPS
    assert report["attempts"][0]["seconds"] > 120


def test_remaining_allowance_never_truncates_an_explicit_attempt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    documents = simulated_workers(monkeypatch, setup=TOTAL - CAPS["overhead"] - 350)
    report = run_delivery_experiment(
        tmp_path / "packet", max_seconds=TOTAL, repetitions=1, attempt_budgets=CAPS
    )
    assert documents == []
    assert report["attempts"] == []
    skipped = [row for row in report["unsupported"] if row["phase"] == "pilot"]
    assert len(skipped) == 11
    assert all(
        row["reason"] == "insufficient remaining allowance for full planned reservations"
        for row in skipped
    )


def test_complete_matrix_admitted_before_creating_output(tmp_path: Path) -> None:
    out = tmp_path / "packet"
    with pytest.raises(ValueError, match="budget|allowance|max_seconds"):
        run_delivery_experiment(out, max_seconds=TOTAL - 1, repetitions=1, attempt_budgets=CAPS)
    assert not out.exists()


def test_target_run_cli_passes_declared_delivery_budgets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import runpy
    import sys
    from dataclasses import asdict

    from r0.modules import delivery as delivery
    from r0.modules.training import TrainingConfig

    document = {
        "manifest": delivery.build_manifest(small=True).document(),
        "training": asdict(TrainingConfig()),
        "batch_datasets": 1,
        "storage_bytes": 2**30,
        "benchmark_budgets": {"delivery": CAPS},
    }
    config = tmp_path / "run.json"
    config.write_text(json.dumps(document))
    received: dict[str, Any] = {}

    def run(_out: Path, **options: Any) -> dict[str, Any]:
        received.update(options)
        return dict(
            status="COMPLETED", seconds=0, recommendation="fixture", hosted_execution="NOT_RUN"
        )

    monkeypatch.setattr(delivery, "run_delivery_experiment", run)
    script = Path(__file__).parents[2] / "scripts" / "delivery_benchmark.py"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(script),
            "--target-run",
            str(config),
            "--out",
            str(tmp_path / "out"),
            "--seconds",
            str(TOTAL),
            "--repetitions",
            "1",
        ],
    )
    with pytest.raises(SystemExit) as stopped:
        runpy.run_path(str(script), run_name="__main__")
    assert stopped.value.code == 0
    assert received["attempt_budgets"] == CAPS
    assert received["max_seconds"] == TOTAL


def test_exact_sum_envelope_covers_setup_and_near_cap_workers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    documents = simulated_workers(monkeypatch, setup=5.0, near_caps=True)
    report = run_delivery_experiment(
        tmp_path / "packet", max_seconds=TOTAL, repetitions=1, attempt_budgets=CAPS
    )
    assert len(documents) == 19
    assert all(row["status"] == "COMPLETED" for row in report["attempts"])
    assert report["budget_plan"]["cleanup_seconds"] == 2
