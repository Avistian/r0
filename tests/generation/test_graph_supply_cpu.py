"""Cloud-free tests of the separately reserved CPU-only app."""

import json
import sys
from decimal import Decimal
from importlib import import_module
from pathlib import Path
from typing import Any

import pytest


@pytest.fixture
def cpu(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", *sys.path])
    return import_module("graph_supply.modal_cpu")


def test_cpu_limits_and_guard(cpu: Any, tmp_path: Path) -> None:
    options = cpu.resources("profile")
    assert options["cpu"] == (64, 64)
    assert options["memory"] == (131072, 131072)
    assert options["max_containers"] == 1
    assert options["retries"] == 0
    assert "gpu" not in options
    prior = tmp_path / "prior.jsonl"
    original = json.dumps(dict(reserved_total_usd="248.50", cumulative_limit_usd=250)) + "\n"
    prior.write_text(original)
    first = cpu.reserve(prior, "profile", "1" * 40, "a" * 64)
    assert Decimal("0.75") < Decimal(first["usd"]) < Decimal("1.50")
    assert Decimal(first["gross_usd"]) == Decimal("248.50") + Decimal(first["usd"])
    with pytest.raises(ValueError, match="cap"):
        cpu.reserve(prior, "profile", "1" * 40, "b" * 64)
    assert prior.read_text() == original
    assert len((tmp_path / cpu.LEDGER).read_text().splitlines()) == 1
    with pytest.raises(ValueError, match="phase"):
        cpu.resources("training")


def test_inline_evidence_chunks_are_complete_and_ordered(cpu: Any) -> None:
    import gzip
    import hashlib
    import random

    raw = random.Random(367).randbytes(1_200_000)
    checksum = hashlib.sha256(raw).hexdigest()
    lease: dict[Any, Any] = {"started": True}
    parts = cpu.store_report(lease, raw)
    assert parts >= 3
    assert max(map(len, [v for k, v in lease.items() if k != "started"])) <= 512 * 1024
    assert cpu.load_report(lease, parts, checksum) == raw
    lease[1] = gzip.compress(b"not a shard")
    with pytest.raises(ValueError, match="evidence"):
        cpu.load_report(lease, parts, checksum)
    del lease[1]
    with pytest.raises(ValueError, match="evidence"):
        cpu.load_report(lease, parts, checksum)


@pytest.mark.parametrize("phase", ["delivery", "sprint"])
def test_delivery_phase_charges_every_height_and_limits_cpus(cpu: Any, phase: str) -> None:
    delivery = import_module("graph_supply.delivery")
    options = cpu.resources(phase)
    assert options["cpu"] == (64, 64)
    assert options["block_network"] is True
    assert "gpu" not in options
    cases = delivery.cases(phase)
    assert {r.rows for r in cases} == {4096, 10000, 10240, 25000, 60000}
    assert all(r.mfu == 0.50 and r.count % r.batch == 0 for r in cases)
    assert all(r.rows != 4096 or r.count % 200 == 0 for r in cases)
    assert sum(r.limit for r in cases) <= options["timeout"] - 65
    assert all(r.workers + 1 <= 64 for r in cases)
    assert cpu.maximum_usd(phase) < Decimal("2")


def test_stress_trial_repeats_the_two_unqualified_shapes(cpu: Any) -> None:
    delivery = import_module("graph_supply.delivery")
    trials = delivery.cases("pace")
    assert {q.rows for q in trials} == {4096, 10240}
    assert sum(q.limit for q in trials) <= cpu.resources("pace")["timeout"] - 65
    assert all(q.mfu == 0.5 and q.workers == 63 for q in trials)
    assert cpu.maximum_usd("pace") < Decimal("1")


def test_cpu_worker_forces_the_budget_even_when_host_overrides_blas(cpu: Any) -> None:
    env = cpu.child_environment({"OPENBLAS_NUM_THREADS": "64", "PYTHONHASHSEED": "42"})
    assert env["OPENBLAS_NUM_THREADS"] == env["OMP_THREAD_LIMIT"] == "1"
    assert env["PYTHONHASHSEED"] == "0"
    assert env["CUDA_VISIBLE_DEVICES"] == ""
    worker = import_module("graph_supply.worker")
    assert worker.pool_settings([dict(prefix="blas", num_threads=1)]) == [["blas", 1]]
    with pytest.raises(RuntimeError, match="thread"):
        worker.pool_settings([dict(prefix="nested", num_threads=2)])


def test_matrix_covers_full_width_census_heights_and_production_replays(cpu: Any) -> None:
    from collections import Counter

    worker = import_module("graph_supply.worker")
    cases = worker.matrix_cases()
    grids: Counter[tuple[str, int, str]] = Counter()
    equal: Counter[tuple[str, int]] = Counter()
    for case in cases:
        kind, _ = case
        d = worker.describe(case)
        assert d["width"] == 512
        if kind == "matrix":
            grids[d["kind"], d["rows"], d["mechanism"]] += 1
        if kind == "parity":
            grids[kind, d["rows"], d["mechanism"]] += 1
        if kind == "equal":
            assert d["rows"] == 4096
            equal[d["family"], d["classes"]] += 1
    assert len(equal) == 48 * 3
    assert set(equal.values()) == {2}
    for size in (4096, 10000, 10240, 25000, 60000):
        for mechanism in ("mlp", "tree", "gp", "disc", "em", "lin", "quad", "prod"):
            for name in ("kernel", "graph", "parity"):
                assert grids[name, size, mechanism] == 4
        panel = [j for k, j in cases if k == "scheduled" and j.rows == size]
        assert len(panel) >= 24
        assert {j.group for j in panel} == {"native", "typed", "history", "nine-wide"}
    assert any(k == "replay" and j.address == 1005000079 for k, j in cases)


def test_soak_covers_every_shape_and_demand_with_fresh_addresses(cpu: Any) -> None:
    delivery = import_module("graph_supply.delivery")
    demand = import_module("graph_supply.demand")
    phases = delivery.cases("soak")
    options = cpu.resources("soak")
    assert options["cpu"] == (64, 64)
    assert options["max_containers"] == 1
    assert "gpu" not in options
    assert len({c.offset for c in phases}) == len(phases) == 15
    assert len({c.name for c in phases}) == len(phases)
    assert sum(c.limit for c in phases) <= options["timeout"] - 65
    for height in demand.ROWS:
        assert {c.mfu for c in phases if c.rows == height} == {0.3, 0.4, 0.5}
    for c in phases:
        rate = demand.tables_per_second(c.rows, 512, c.mfu)
        assert c.count / rate < c.limit * 0.95
        assert c.workers + 1 <= 64
        assert c.count >= c.workers * (3 if c.mfu == 0.5 else 2)
        assert c.memory * c.workers <= 108 * 1024
        if c.rows == 4096:
            assert c.count % 200 == 0
            if c.mfu == 0.50:
                assert c.count / rate >= 1800
        else:
            assert c.batch == 1
    assert cpu.maximum_usd("soak") < Decimal("4.51")
