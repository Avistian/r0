"""User-facing cost policy creation, replay, guarded resume and strict refusal."""

import io
import json
from pathlib import Path
from typing import Any

import pytest

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.cli import run


def request_document() -> dict[str, Any]:
    request = g.RunRequest(
        p.LinearRecipe(rows=16, context_rows=8, features=1, signal_features=1, active_features=1),
        seed=5,
        count=1,
        group_size=1,
        max_seconds=30,
        max_bytes=8_000_000,
        sampling=g.RecipeSampling("polynomial"),
    )
    return {
        "version": "cost-aware-request-v1",
        "template": json.loads(g.CoveragePlan((g.CoverageStratum("a", request),), 1).to_json()),
        "estimates": [{"key": "a", "microseconds": 1000, "evidence": "authored test"}],
        "estimate_limit_microseconds": 1000,
    }


def invoke(args: list[str]) -> dict[str, Any]:
    stdout, stderr = io.StringIO(), io.StringIO()
    run(args, stdout=stdout, stderr=stderr)
    assert not stderr.getvalue()
    return json.loads(stdout.getvalue())


def test_create_generate_resume_and_inspect_cost_cli(tmp_path: Path) -> None:
    config = tmp_path / "request.json"
    receipt = tmp_path / "allocation.json"
    config.write_text(json.dumps(request_document()))
    plan_args = ["plan-cost-aware", "--config", str(config), "--out", str(receipt)]
    planned = invoke(plan_args)
    before = receipt.read_bytes()
    assert invoke(plan_args) == planned
    assert receipt.read_bytes() == before
    assert planned["actual_compute"] == "NOT_MEASURED"
    output = tmp_path / "run"
    args = ["generate-cost-aware", "--config", str(receipt), "--out", str(output), "--shard", "0"]
    for count in (1, 0):
        report = invoke(args)
        assert report["generated"] == count
        assert report["cost_allocation_id"] == planned["cost_allocation_id"]
    report = invoke(["inspect-cost-aware", "--config", str(receipt), "--out", str(output)])
    assert report["coverage"]["totals"]["committed"] == 1
    assert report["estimated_microseconds"] == 1000
    changed = request_document()
    changed["estimates"][0]["evidence"] = "different assumption"
    config.write_text(json.dumps(changed))
    with pytest.raises(SystemExit) as error:
        invoke(plan_args)
    assert error.value.code == 2
    assert receipt.read_bytes() == before


@pytest.mark.parametrize(
    ("command", "extra"),
    [
        ("generate-cost-aware", []),
        ("plan-cost-aware", ["--shard", "0"]),
        ("inspect-cost-aware", ["--shard", "0"]),
        ("plan-cost-aware", ["--expected", "x"]),
    ],
)
def test_cost_cli_invalid_flags(command: str, extra: list[str]) -> None:
    with pytest.raises(SystemExit) as error:
        invoke([command, "--config", "missing", "--out", "missing", *extra])
    assert error.value.code == 2


@pytest.mark.parametrize("mutation", ["cost", "limit", "version", "extra", "estimates", "missing"])
def test_bad_request_leaves_no_receipt(tmp_path: Path, mutation: str) -> None:
    value = request_document()
    if mutation == "cost":
        value["estimates"][0]["microseconds"] = True
    elif mutation == "limit":
        value["estimate_limit_microseconds"] = 999
    elif mutation == "version":
        value["version"] = "unknown"
    elif mutation == "extra":
        value["unrecognized"] = 1
    elif mutation == "estimates":
        value["estimates"] = [0]
    else:
        del value["template"]
    config, output = tmp_path / "request.json", tmp_path / "allocation.json"
    config.write_text(json.dumps(value))
    with pytest.raises(SystemExit) as error:
        invoke(["plan-cost-aware", "--config", str(config), "--out", str(output)])
    assert error.value.code == 2
    assert not output.exists()


def test_quiet_creation_and_bounded_read(tmp_path: Path) -> None:
    config, output = tmp_path / "request.json", tmp_path / "allocation.json"
    config.write_text(json.dumps(request_document()))
    stdout, stderr = io.StringIO(), io.StringIO()
    args = ["plan-cost-aware", "--config", str(config), "--out", str(output), "--quiet"]
    run(args, stdout=stdout, stderr=stderr)
    assert output.exists()
    assert not stdout.getvalue()
    assert not stderr.getvalue()
    config.write_bytes(b" " * (16 * 1024**2 + 1))
    with pytest.raises(SystemExit) as error:
        run(args, stdout=stdout, stderr=stderr)
    assert error.value.code == 2
    assert "exceeds 16 MiB" in stderr.getvalue()
