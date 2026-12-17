"""Public CPU operator commands use generated files and no external services."""

import json
import runpy
import sys
from pathlib import Path
from typing import Any

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts/mixture367"


def cli(monkeypatch: pytest.MonkeyPatch, script: str, *args: object) -> int:
    path = SCRIPTS / f"{script}.py"
    monkeypatch.setattr(sys, "path", [str(SCRIPTS), *sys.path])
    monkeypatch.setattr(sys, "argv", [str(path), *map(str, args)])
    try:
        runpy.run_path(str(path), run_name="__main__")
    except SystemExit as error:
        return int(str(error.code or 0))
    return 0


def measurement(path: Path, **changes: Any) -> Path:
    fields = dict(
        status="COMPLETED",
        arm="native",
        probe=True,
        steps=200,
        batch_datasets=4,
        tasks=800,
        examples=819200,
        seconds=200,
        run_id="run-1",
        tables_per_second=4,
        wait_fraction=0.02,
        mfu=0.15,
        peak_gib=48,
        max_active=64,
        above_256=0,
        at_512=0,
        seed=36701,
    )
    path.write_text(json.dumps({**fields, **changes}))
    return path


def test_lower_mfu_is_visible_but_waived(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "mfu.jsonl").write_text('{"rows":4096')
    assert cli(monkeypatch, "read_probe_gate", measurement(tmp_path / "measurement.json")) == 0
    text = capsys.readouterr().out
    for term in (
        "MFU below floor - waived for #367",
        "training thread",
        "packing",
        "reader",
        "max_active=64",
        "above_256=0",
        "at_512=0",
        "800",
        "64",
        "PASS",
    ):
        assert term in text


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("wait_fraction", 0.05),
        ("peak_gib", 64),
        ("tables_per_second", 2.99),
        ("mfu", float("nan")),
        ("wait_fraction", None),
        ("probe", False),
        ("steps", 199),
    ],
)
def test_bad_probes_fail(
    field: str,
    value: object,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert cli(monkeypatch, "read_probe_gate", measurement(tmp_path / "m", **{field: value})) != 0
    assert "FAIL" in capsys.readouterr().out


def test_receipt_uses_measured_amounts_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = measurement(tmp_path / "measurement.json")
    out = tmp_path / "receipt.json"
    args = (
        path,
        "--usd-per-hour",
        "3",
        "--rate-source",
        "operator",
        "--extra-usd-per-run",
        "0.1",
        "--out",
        out,
    )
    for value in ("nan", "-1", "0"):
        assert cli(monkeypatch, "operator_receipt", *args, "--observed-usd", value) != 0
        assert not out.exists()
    assert cli(monkeypatch, "operator_receipt", *args, "--observed-usd", "0.5") == 0
    assert json.loads(out.read_bytes()) == dict(
        arm="native",
        run_id="run-1",
        status="MEASURED",
        updates=200,
        batch_datasets=4,
        rows=4096,
        context_rows=3072,
        max_features=512,
        seconds=200,
        observed_usd=0.5,
        usd_per_hour=3,
        rate_source="operator",
        extra_usd_per_run=0.1,
    )
    assert cli(monkeypatch, "operator_receipt", *args, "--observed-usd", "0.9") != 0
    out.unlink()
    measurement(path, batch_datasets=8)
    assert cli(monkeypatch, "operator_receipt", *args, "--observed-usd", "1") != 0
    assert not out.exists()


def test_packet_binds_charged_attempt_and_detects_missing_cost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = tmp_path / "probe"
    trace = run / "training/attempts/attempt1/trace.jsonl"
    trace.parent.mkdir(parents=True)
    trace.write_text('{"config":{"seed":36701}}\n')
    pool = tmp_path / "source/native/pool"
    (pool / "ready").mkdir(parents=True)
    (pool.parent / "audit").mkdir()
    for file in (
        "published.json",
        "selection.jsonl",
        "ready/schedule.json",
        "../audit/result.json",
    ):
        (pool / file).write_text("{}")
    path = measurement(
        run / "measurement.json", attempts=["attempt1"], checkpoints=[{"manifest_sha256": "a" * 64}]
    )
    assert (
        cli(
            monkeypatch,
            "operator_receipt",
            path,
            "--observed-usd",
            "0.5",
            "--usd-per-hour",
            "3",
            "--rate-source",
            "operator",
            "--extra-usd-per-run",
            "0",
            "--out",
            run / "receipt.json",
        )
        == 0
    )
    args = ("--root", tmp_path, "--phase", "probe", "--pools", pool.parents[1], "--arm", "native")
    for charge, expected in (("0.4", 2), ("0.5", 0)):
        values = iter(["generated", "2026-12-14T10:00:00Z", f"0 0 {charge} 0 0 0"])
        from unittest.mock import Mock

        monkeypatch.setattr("builtins.input", Mock(side_effect=values))
        assert cli(monkeypatch, "operator_packet", *args) == expected
    packet = json.loads((tmp_path / "probe.json").read_bytes())
    proof = json.loads((tmp_path / packet["probe"]["proof"]).read_bytes())
    assert "attempt1" in (tmp_path / proof["budget_ledger"]).read_text()
    assert set(packet["draws"]) == {"native", "history", "nine-wide", "equal-weight"}


def test_context_gate_rejects_constant_predictions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for binary, expected in ((0.5, 0), (1.0, 2)):
        path = measurement(
            tmp_path / "m",
            execution_profile="a100-context-v2",
            context_ratios={"binary": binary, "regression": 0.2},
        )
        assert cli(monkeypatch, "read_probe_gate", path) == expected
