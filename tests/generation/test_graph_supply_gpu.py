import json
import sys
from decimal import Decimal
from importlib import import_module
from pathlib import Path
from typing import Any

import pytest


@pytest.fixture
def gpu(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", *sys.path])
    return import_module("graph_supply.gpu_budget")


@pytest.mark.parametrize("phase", ["resident", "live"])
def test_gpu_is_one_bounded_a100_with_explicit_opt_in(gpu: Any, phase: str) -> None:
    limits = gpu.resources(phase)
    assert limits["gpu"] == "A100-80GB"
    assert limits["cpu"][0] == limits["cpu"][1] <= 64
    assert limits["max_containers"] == 1
    assert limits["retries"] == 0
    assert limits["block_network"]
    assert limits["single_use_containers"]
    assert Decimal("0.50") < gpu.maximum_usd(phase) < 2

    cpu = import_module("graph_supply.modal_cpu")
    assert cpu.child_environment(dict(CUDA_VISIBLE_DEVICES="9"))["CUDA_VISIBLE_DEVICES"] == ""
    assert "CUDA_VISIBLE_DEVICES" not in gpu.environment()
    assert gpu.environment()["TRITON_DEFAULT_FP_FUSION"] == "1"
    with pytest.raises(ValueError, match="unrecognized"):
        gpu.resources("profile")
    with pytest.raises(ValueError, match="unrecognized"):
        cpu.resources(phase)


def test_gpu_reservations_cannot_erase_or_overrun_either_cap(gpu: Any, tmp_path: Path) -> None:
    base = tmp_path / "prior.jsonl"
    base.write_text(json.dumps(dict(reserved_total_usd="249.00", cumulative_limit_usd=250)) + "\n")
    cpu = import_module("graph_supply.modal_cpu")
    old = cpu.reserve(base, "pace", "1" * 40, "a" * 64)
    sealed = base.read_bytes(), (tmp_path / cpu.LEDGER).read_bytes()
    cost = gpu.maximum_usd("resident")
    assert Decimal("325") == gpu.MAXIMUM
    assert Decimal("75") == gpu.ADDITIONAL
    n = int(Decimal("75") // cost)
    for i in range(1, n + 1):
        row = gpu.reserve(base, "resident", "2" * 40, "b" * 64)
        assert Decimal(row["gross_usd"]) == Decimal(old["gross_usd"]) + i * cost
        assert Decimal(row["gpu_total_usd"]) == i * cost
        assert Decimal(row["gross_usd"]) <= 325
    with pytest.raises(ValueError, match="cap"):
        gpu.reserve(base, "resident", "2" * 40, "b" * 64)
    assert len((tmp_path / gpu.LEDGER).read_text().splitlines()) == n
    assert sealed == (base.read_bytes(), (tmp_path / cpu.LEDGER).read_bytes())
    # Losing a prior charge is not a new allowance.
    (tmp_path / cpu.LEDGER).write_text("")
    with pytest.raises(ValueError, match="prior"):
        gpu.reserve(base, "resident", "2" * 40, "b" * 64)


def test_a100_cli_defaults_to_local_estimate_only(
    gpu: Any, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cli = import_module("graph_supply.modal_a100")
    assert (
        cli.main(
            [
                "--upstream",
                str(tmp_path),
                "--prior-ledger",
                str(tmp_path / "absent.jsonl"),
                "--out",
                str(tmp_path / "absent"),
                "--phase",
                "resident",
            ]
        )
        == 0
    )
    report = json.loads(capsys.readouterr().out)
    assert Decimal(report["usd"]) == gpu.maximum_usd("resident")
    assert list(tmp_path.iterdir()) == []


def test_resident_comparisons_keep_recipe_and_batch_fixed(gpu: Any) -> None:

    app = import_module("graph_supply.a100")
    cases = app.resident_cases()
    names = [c.name for c in cases]
    assert len(set(names)) == len(cases)
    assert {q.rows for q in cases} >= {4096, 10240}
    full = [c for c in cases if c.rows == 4096 and c.width == 512 and c.classification]
    assert {c.column_tile for c in full} >= {None, 8, 64}
    assert {c.row_tokens for c in full} >= {16384, 262144}
    assert all(c.warmup >= 2 and c.steps >= 4 for c in cases)
    assert all(c.width == 512 for c in cases)
    assert {c.classification for c in cases} == {True, False}
    assert len({app.request(c).address for c in full}) == 1
    assert {app.request(c).classes for c in full} == {2}
    with pytest.raises(RuntimeError, match="one A100"):
        app.verify_device(0, "cpu", 0, False)
    with pytest.raises(RuntimeError, match="one A100"):
        app.verify_device(1, "NVIDIA A100", 40 * 2**30, True)
    with pytest.raises(RuntimeError, match="one A100"):
        app.verify_device(2, "NVIDIA A100", 80 * 2**30, True)


def test_only_completed_trials_have_utilization(gpu: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    import torch

    app = import_module("graph_supply.a100")
    records: list[dict[str, Any]] = []

    def mock_trial(
        case: Any, batch: Any, device: Any, emit: Any, *, profile: bool
    ) -> dict[str, Any]:
        if profile:
            return dict(device=[], host=[], backends={})
        if case.column_tile is None:
            raise torch.cuda.OutOfMemoryError("expected refusal")
        return dict(peak_gib=75.0) | app.learner.rates(
            [dict(classification=case.classification, count=1)] * case.steps,
            rows=case.rows,
            features=case.width,
            elapsed=1.0,
            wait=0,
        )

    def mock_input(*args: Any) -> None:
        return None

    monkeypatch.setattr(app, "resident_input", mock_input)
    monkeypatch.setattr(app, "trial", mock_trial)
    monkeypatch.setattr(app, "memory", lambda: dict(peak_gib=75.0))
    monkeypatch.setattr(
        app,
        "torch",
        SimpleNamespace(
            cuda=SimpleNamespace(
                empty_cache=lambda: None,
                reset_peak_memory_stats=lambda: None,
                OutOfMemoryError=torch.cuda.OutOfMemoryError,
            )
        ),
    )
    app.resident(None, records.append)
    json.dumps(records, allow_nan=False)
    assert len(records) == len(app.resident_cases()) + 1
    assert sum(r["status"] == "oom" for r in records) == 1
    assert all(
        ("mfu" in r) == (r["section"] == "resident" and r["status"] == "complete") for r in records
    )
