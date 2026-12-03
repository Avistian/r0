"""Exercise real pytest collection, failures and complete shard reconciliation."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

SCRIPT = Path("scripts/test_shards.py").resolve()


def run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args], capture_output=True, text=True, timeout=120
    )


def shards() -> ModuleType:
    spec = importlib.util.spec_from_file_location("test_shards_script", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_suite(root: Path) -> Path:
    root.mkdir()
    (root / "test_wide.py").write_text(
        "import pytest\n"
        "@pytest.mark.parametrize('value', range(7))\n"
        "def test_value(value): assert value >= 0\n"
        "@pytest.mark.skip(reason='expected skip')\n"
        "def test_skip(): pass\n"
    )
    (root / "test_middle.py").write_text("def test_a(): pass\ndef test_b(): pass\n")
    (root / "test_small.py").write_text("def test_only(): pass\n")
    return root


def test_shards_run_every_parameter_and_detect_missing_duplicate_or_failed_receipts(
    tmp_path: Path,
) -> None:
    suite = write_suite(tmp_path / "suite")
    out = tmp_path / "receipts"
    for index in range(3):
        result = run("--count", "3", "--index", str(index), "--out", str(out), str(suite))
        assert result.returncode == 0, result.stdout + result.stderr
    command = ("--verify", "--count", "3", "--out", str(out))
    result = run(*command)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "11 test cases executed exactly once" in result.stdout
    path = out / "shard-0.json"
    original = path.read_text()
    mutations: tuple[tuple[str, Any], ...] = (
        ("finished", []),
        ("exitstatus", 1),
        ("collected", []),
        ("index", 1),
        ("selected", []),
    )
    for field, value in mutations:
        record = json.loads(original)
        record[field] = value
        path.write_text(json.dumps(record))
        assert run(*command).returncode != 0
    path.unlink()
    assert run(*command).returncode != 0


def test_failing_pytest_propagates_failure(tmp_path: Path) -> None:
    suite = tmp_path / "test_failure.py"
    suite.write_text("def test_failure(): assert False\n")
    out = tmp_path / "receipts"
    result = run("--count", "1", "--index", "0", "--out", str(out), str(suite))
    assert result.returncode == 1
    assert json.loads((out / "shard-0.json").read_text())["exitstatus"] == 1
    assert run("--verify", "--count", "1", "--out", str(out)).returncode != 0


def test_files_stay_whole_and_balance_recorded_cost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = shards()
    record = tmp_path / "durations.json"
    record.write_text(
        json.dumps({"unrecorded_seconds_per_test": 1.0, "seconds": {"b.py": 12.0, "c.py": 6.0}})
    )
    monkeypatch.setattr(module, "DURATIONS", record)
    ids = [f"a.py::t{i}" for i in range(5)] + ["b.py::t", "c.py::t0", "c.py::t1", "d.py::t"]
    assignment = module.assign(list(reversed(ids)), 2)
    # b (12 s) alone; c (6 s), a (5 unrecorded cases) and d (1) fill the other.
    assert assignment == [["b.py::t"], sorted(ids[:5] + ["c.py::t0", "c.py::t1", "d.py::t"])]
    assert module.assign(ids, 2) == assignment
    spread: list[list[str]] = module.assign(ids, 7)
    assert sorted(nodeid for shard in spread for nodeid in shard) == sorted(ids)


def test_shards_without_files_succeed(tmp_path: Path) -> None:
    suite = tmp_path / "test_one.py"
    suite.write_text("def test_one(): pass\n")
    out = tmp_path / "receipts"
    for index in range(2):
        result = run("--count", "2", "--index", str(index), "--out", str(out), str(suite))
        assert result.returncode == 0, result.stdout + result.stderr
    assert run("--verify", "--count", "2", "--out", str(out)).returncode == 0


def test_parallel_runs_all_shards_and_reports_failures(tmp_path: Path) -> None:
    suite = write_suite(tmp_path / "suite")
    out = tmp_path / "receipts"
    out.mkdir()
    (out / "shard-5.json").write_text("{}")
    result = run("--parallel", "--count", "3", "--out", str(out), str(suite))
    assert result.returncode == 0, result.stdout + result.stderr
    assert "11 test cases executed exactly once across 3 shards" in result.stdout
    (suite / "test_small.py").write_text("def test_only(): assert False\n")
    result = run("--parallel", "--count", "3", "--out", str(out), str(suite))
    assert result.returncode == 1
    assert "test_only" in result.stdout


def test_recorded_durations_sum_each_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    suite = write_suite(tmp_path / "suite")
    out = tmp_path / "receipts"
    assert run("--parallel", "--count", "2", "--out", str(out), str(suite)).returncode == 0
    module = shards()
    record = tmp_path / "durations.json"
    monkeypatch.setattr(module, "DURATIONS", record)
    monkeypatch.setattr(module, "RECORD_MIN_SECONDS", 0.0)
    assert module.record_durations(out, 2) == 0
    seconds = json.loads(record.read_text())["seconds"]
    assert sorted(Path(name).name for name in seconds) == [
        "test_middle.py",
        "test_small.py",
        "test_wide.py",
    ]
    assert all(value >= 0 for value in seconds.values())
    monkeypatch.setattr(module, "RECORD_MIN_SECONDS", 1e9)
    assert module.record_durations(out, 2) == 0
    data = json.loads(record.read_text())
    assert data["seconds"] == {}
    assert data["unrecorded_seconds_per_test"] >= 0


def test_verification_reuses_successful_shards_and_prefers_latest_attempt(tmp_path: Path) -> None:
    suite = tmp_path / "test_sample.py"
    suite.write_text("def test_a(): pass\ndef test_b(): pass\n")
    out = tmp_path / "artifacts"
    for index in range(2):
        destination = out / f"test-shard-{index}-12345-1"
        result = run("--count", "2", "--index", str(index), "--out", str(destination), str(suite))
        assert result.returncode == 0, result.stdout + result.stderr
    command = ("--verify", "--count", "2", "--out", str(out))
    # An aggregate-only retry has no new shard artifacts; all first-attempt
    # successes must remain eligible, without mixing another workflow run.
    assert run(*command).returncode == 0
    old = out / "test-shard-1-12345-1" / "shard-1.json"
    latest = out / "test-shard-1-12345-2"
    latest.mkdir()
    record = json.loads(old.read_text())
    record["exitstatus"] = 1
    (latest / "shard-1.json").write_text(json.dumps(record))
    assert run(*command).returncode != 0  # never fall back to an earlier success
    record["exitstatus"] = 0
    (latest / "shard-1.json").write_text(json.dumps(record))
    assert run(*command).returncode == 0
    (latest / "shard-1.json").unlink()
    assert run(*command).returncode != 0  # interrupted latest upload is not success
    latest.rmdir()
    foreign = out / "test-shard-1-99999-2"
    foreign.mkdir()
    (foreign / "shard-1.json").write_text(json.dumps(record))
    assert run(*command).returncode != 0
