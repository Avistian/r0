"""Explicit reservations cover the entire unchanged supply matrix."""

import json
import os
import platform
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from r0.modules import delivery as d
from r0.modules.training import TrainingConfig

CAPS = {"pilot": 500.0, "comparison": 600.0, "diagnostic": 400.0, "overhead": 100.0}


def test_budget_planner_counts_full_matrix_and_overhead() -> None:
    plan = d.plan_benchmark_budget("supply", CAPS, repetitions=3, batch_count=2)
    assert plan["attempt_counts"] == {"pilot": 2, "comparison": 24, "diagnostic": 1}
    assert plan["required_seconds"] == 15900
    assert plan["overhead_seconds"] == 100
    delivery = d.plan_benchmark_budget(
        "delivery", {"pilot": 1, "comparison": 2, "recovery": 3, "overhead": 4}, repetitions=3
    )
    assert delivery["required_seconds"] == 60


@pytest.mark.parametrize("value", [0, -1, True, float("nan"), float("inf")])
def test_bad_caps_rejected_before_output(tmp_path: Path, value: float) -> None:
    with pytest.raises(ValueError, match="finite positive"):
        d.run_supply_experiment(
            tmp_path / "packet", max_seconds=20000, attempt_budgets={**CAPS, "pilot": value}
        )
    assert not (tmp_path / "packet").exists()


def test_incomplete_budget_matrix_rejected_before_output(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="matrix"):
        d.run_supply_experiment(tmp_path / "packet", max_seconds=15899, attempt_budgets=CAPS)
    assert not (tmp_path / "packet").exists()


@pytest.mark.parametrize("setup_delay", [0, 50, 100])
def test_explicit_caps_are_not_clamped_and_setup_exhaustion_is_retained(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, setup_delay: float
) -> None:
    clock = [100.0]
    documents: list[dict[str, Any]] = []

    def git(command: list[str], **_kwargs: Any) -> str:
        if command[1] == "diff":
            clock[0] += setup_delay
        return "fixture-revision" if command[1] == "rev-parse" else ""

    def worker(command: list[str], **_kwargs: Any) -> Any:
        folder = Path(command[-1])
        doc = json.loads((folder / "input.json").read_text())
        documents.append(doc)
        (folder / "report.json").write_text(
            json.dumps(
                {
                    "status": "COMPLETED",
                    "targets_per_second": 1.0,
                    "peak_gpu_bytes": 0,
                    "data_wait_fraction": 0.1,
                    "measured_seconds": 60,
                    "pipeline_profile": {
                        key: 0.0
                        for key in (
                            "retrieval_seconds",
                            "deserialization_seconds",
                            "episode_seconds",
                            "scheduling_logging_seconds",
                            "learner_wall_seconds",
                        )
                    },
                    "generator_profile": {"strata": {}},
                }
            )
        )
        clock[0] += doc["training"]["max_wall_seconds"] - 0.5
        return SimpleNamespace(returncode=0, poll=lambda: 0, wait=lambda: 0)

    monkeypatch.setattr(time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(platform, "platform", lambda: "fixture-platform")
    monkeypatch.setattr(subprocess, "check_output", git)
    monkeypatch.setattr(subprocess, "Popen", worker)

    def affinity(_pid: int) -> set[int]:
        return set(range(8))

    monkeypatch.setattr(os, "sched_getaffinity", affinity)
    manifest = d.build_manifest(small=True)
    report = d.run_supply_experiment(
        tmp_path / "packet",
        max_seconds=15900,
        attempt_budgets=CAPS,
        manifest=manifest,
        training_config=TrainingConfig(max_memory_gib=32, tracking="disabled"),
        warmup_seconds=10,
        measure_seconds=60,
        min_updates=8,
    )
    if setup_delay == 100:
        assert documents == []
        assert report["status"] == "INCOMPLETE"
        assert report["unsupported"][0]["reason"] == "remaining attempt reservations do not fit"
        assert report["unsupported"][0]["required_seconds"] == 500
    else:
        assert len(documents) == 27  # two pilots, diagnostic, eight conditions x three repeats
        for attempt, doc in zip(report["attempts"], documents, strict=True):
            phase = "pilot" if attempt["phase"] == "batch-pilot" else attempt["phase"]
            assert attempt["reserved_seconds"] == CAPS[phase]
            assert doc["training"]["max_wall_seconds"] == CAPS[phase]
            assert doc["manifest"] == manifest.document()
            if phase == "comparison":
                assert doc["supply"]["warmup_seconds"] == 10
                assert doc["supply"]["measure_seconds"] == 60
                assert doc["supply"]["min_updates"] == 8
    assert report["attempt_budgets"] == CAPS


@pytest.mark.parametrize("budgets", [{"pilot": 1}, {**CAPS, "extra": 1}])
def test_exact_budget_keys_required(budgets: dict[str, float]) -> None:
    with pytest.raises(ValueError, match="exactly"):
        d.plan_benchmark_budget("supply", budgets, repetitions=3)


def test_legacy_and_explicit_outer_limits_remain_bounded(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="3600"):
        d.run_supply_experiment(tmp_path / "legacy", max_seconds=3601)
    with pytest.raises(ValueError, match="86400"):
        d.run_supply_experiment(tmp_path / "explicit", max_seconds=86401, attempt_budgets=CAPS)
    assert list(tmp_path.iterdir()) == []
