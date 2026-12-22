import json
import math
import multiprocessing
import os
from dataclasses import replace
from pathlib import Path

import pytest

from r0.modules.delivery import build_manifest, run_supply_case
from r0.modules.model import LearnerConfig
from r0.modules.training import TrainingConfig

WORKERS = 2


def _supply_config(backend: str, model: LearnerConfig) -> TrainingConfig:
    config = TrainingConfig(model=model, tracking="disabled", max_steps=1000)
    if backend == "threads":
        return config
    # The guard sums the learner and its descendants. Match the supply
    # planner's 1 GiB per spawned producer on top of the learner allowance.
    return replace(config, max_memory_gib=config.max_memory_gib + WORKERS)


def test_process_supply_preserves_thread_tasks_and_bounded_accounting(tmp_path: Path) -> None:
    identities: list[list[tuple[str, str]]] = []
    for backend in ("threads", "processes"):
        out = tmp_path / backend
        config = _supply_config(backend, LearnerConfig(max_queries=8))
        report = run_supply_case(
            build_manifest(small=True),
            config,
            out,
            backend=backend,
            workers=WORKERS,
            batch_size=4,
            prefetch=4,
            warmup_seconds=0.01,
            measure_seconds=0.01,
            min_updates=2,
        )
        assert report["status"] == "COMPLETED"
        assert report["accounting_reconciled"]
        assert report["peak_inflight"] <= 16
        assert report["backend"] == backend
        budget = json.loads((out / "budget.json").read_text())
        assert 0 < budget["peak_memory_bytes"] <= budget["limits"]["memory_bytes"]
        assert budget["limits"]["memory_bytes"] == config.max_memory_gib * 2**30
        assert budget["active_since"] is None
        events = [
            json.loads(line) for line in (out / "supply-events.jsonl").read_text().splitlines()
        ]
        generated = {e["index"]: e for e in events if e["event"] == "generated"}
        delivered = [e for e in events if e["event"] == "delivered"]
        identities.append(
            [(generated[e["index"]]["key"], generated[e["index"]]["content"]) for e in delivered]
        )
        if backend == "processes":
            assert all(e["numerical_threads"] == 1 for e in generated.values())
            assert all(e["pid"] != os.getpid() for e in generated.values())
    assert identities[0] == identities[1]


def test_supply_reports_generator_costs_and_separate_batch_preparation(tmp_path: Path) -> None:
    report = run_supply_case(
        build_manifest(small=True),
        TrainingConfig(model=LearnerConfig(max_queries=8), tracking="disabled", max_steps=1000),
        tmp_path,
        batch_size=4,
        warmup_seconds=0.01,
        measure_seconds=0.01,
        min_updates=2,
    )
    costs = report["generator_profile"]["strata"]
    assert set(costs) == {
        "smooth",
        "noisy",
        "binary",
        "multiclass",
        "forest",
        "gp",
        "categorical",
        "missing",
    }
    assert sum(row["datasets"] for row in costs.values()) == report["measured_datasets"]
    for row in costs.values():
        assert row["generation_seconds"] > 0
        assert row["validation_seconds"] >= 0
        assert row["hash_seconds"] > 0
        assert row["cpu_seconds"] > 0
    stages = report["pipeline_profile"]
    assert stages["episode_seconds"] > 0
    assert stages["retrieval_seconds"] >= 0
    assert stages["learner_wall_seconds"] > 0
    assert math.isclose(sum(stages.values()), report["measured_seconds"])


def test_diagnostic_profile_retains_trace_without_qualifying_as_throughput(tmp_path: Path) -> None:
    report = run_supply_case(
        build_manifest(small=True),
        TrainingConfig(model=LearnerConfig(max_queries=8), tracking="disabled", max_steps=1000),
        tmp_path,
        mode="resident",
        batch_size=8,
        warmup_seconds=0.01,
        measure_seconds=0.001,
        min_updates=1,
        profile=True,
    )
    assert report["status"] == "COMPLETED"
    assert report["instrumented"] is True
    diagnostic = json.loads((tmp_path / "operator-profile.json").read_text())
    assert diagnostic["status"] == "COMPLETED"
    assert any("copy" in row["operator"] for row in diagnostic["copy_operators"])
    assert (tmp_path / "operator-trace.json").is_file()
    assert "pack" in (tmp_path / "python-profile.txt").read_text()


def test_process_supply_refuses_an_insufficient_explicit_memory_limit(tmp_path: Path) -> None:
    before = {child.pid for child in multiprocessing.active_children()}
    config = TrainingConfig(max_memory_gib=1 / 1024, tracking="disabled")
    with pytest.raises(ValueError, match="host-memory budget exhausted"):
        run_supply_case(
            build_manifest(small=True), config, tmp_path, backend="processes", workers=WORKERS
        )
    budget = json.loads((tmp_path / "budget.json").read_text())
    assert budget["limits"]["memory_bytes"] == 2**20
    assert budget["updates"] == 0
    assert {child.pid for child in multiprocessing.active_children()} == before


def test_failed_process_training_retains_report_and_reaps_children(tmp_path: Path) -> None:
    before = {child.pid for child in multiprocessing.active_children()}
    with pytest.raises(ValueError, match="shape exceeds"):
        run_supply_case(
            build_manifest(small=True),
            _supply_config("processes", LearnerConfig(max_features=1, max_queries=8)),
            tmp_path,
            backend="processes",
            workers=WORKERS,
            warmup_seconds=0.01,
            measure_seconds=0.01,
            min_updates=1,
        )
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["status"] == "INCOMPLETE"
    assert {child.pid for child in multiprocessing.active_children()} == before
    assert json.loads((tmp_path / "budget.json").read_text())["active_since"] is None
