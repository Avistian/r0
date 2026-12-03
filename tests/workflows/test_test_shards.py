"""Exercise real pytest collection, failures and complete shard reconciliation."""

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

SCRIPT = Path("scripts/test_shards.py").resolve()


def run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args], capture_output=True, text=True, timeout=30
    )


def test_shards_run_every_parameter_and_detect_missing_duplicate_or_failed_receipts(
    tmp_path: Path,
) -> None:
    suite = tmp_path / "test_sample.py"
    suite.write_text(
        "import pytest\n"
        "@pytest.mark.parametrize('value', range(7))\n"
        "def test_value(value): assert value >= 0\n"
        "@pytest.mark.skip(reason='expected skip')\n"
        "def test_skip(): pass\n"
    )
    out = tmp_path / "receipts"
    for index in range(3):
        result = run("--count", "3", "--index", str(index), "--out", str(out), str(suite))
        assert result.returncode == 0, result.stdout + result.stderr
    command = ("--verify", "--count", "3", "--out", str(out))
    result = run(*command)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "8 test cases executed exactly once" in result.stdout
    path = out / "shard-0.json"
    original = path.read_text()
    mutations: tuple[tuple[str, Any], ...] = (
        ("finished", []),
        ("exitstatus", 1),
        ("collected", []),
        ("index", 1),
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
