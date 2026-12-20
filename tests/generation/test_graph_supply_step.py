"""Shape choice can change table count and recomputation, never features or rows."""

import sys
from importlib import import_module
from typing import Any

import pytest


@pytest.fixture
def sizer(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("graph_supply.step_schedule")


@pytest.mark.parametrize(("n", "f", "b"), [(1024, 64, 44), (4096, 256, 3), (4096, 512, 1)])
def test_resident_size_preserves_input_shape_and_respects_the_staircase(
    sizer: Any, n: int, f: int, b: int
) -> None:
    p = sizer.select(n, f)
    assert (p.rows, p.width, p.batch) == (n, f, b)
    assert not p.recompute
    assert p.columns == f
    assert p.peak_gib <= 72
    assert sizer.resident_gib(n, f, b + 1) > 71


@pytest.mark.parametrize("n", [4097, 10000, 10240, 25000, 60000])
def test_long_wide_starts_with_a_small_checkpointed_batch_and_keeps_context(
    sizer: Any, n: int
) -> None:
    p = sizer.select(n, 512)
    assert p.recompute
    assert 1 <= p.batch <= 2
    assert 1 <= p.columns <= p.width
    assert 1 <= p.row_tile <= n * p.batch
    assert p.rows == n
    assert p.width == 512
    assert p.peak_gib <= 72


@pytest.mark.parametrize(("n", "f"), [(63, 128), (60001, 1), (1024, 513), (False, 128), (1000, 0)])
def test_invalid_work_does_not_get_rounded(sizer: Any, n: int, f: int) -> None:
    with pytest.raises(ValueError, match="outside"):
        sizer.select(n, f)


def test_step_down_never_shifts_to_a_different_training_task(sizer: Any) -> None:
    for n, f in [(1003, 57), (4096, 512), (60000, 512)]:
        initial = sizer.select(n, f)
        reduced = initial.smaller()
        assert (n, f) == (reduced.rows, reduced.width)
        assert reduced.batch <= initial.batch
        assert reduced.peak_gib < initial.peak_gib
        assert reduced != initial


def test_cold_measurement_required_before_using_a_larger_calibrated_batch(sizer: Any) -> None:
    p = sizer.select(1024, 64)
    assert p.adjust(68) == p
    assert p.adjust(77) == p.smaller()
    with pytest.raises(ValueError, match="peak"):
        p.adjust(float("nan"))
    higher = p.adjust(52)
    assert higher.batch > p.batch
    assert higher.rows == p.rows
    assert higher.width == p.width


def test_compiled_block_keeps_two_unseen_shapes_and_backward(
    sizer: Any,
) -> None:
    import torch

    from r0.modules.model import TableSchedule

    train = import_module("graph_supply.step_training")
    layer = import_module("graph_supply.learner")
    model = layer.Training(True, device=torch.device("cpu"), profile="cpu", optimizer="adamw")
    engine = train.compile_rows(model.net, backend="eager")
    assert engine == 1
    assert model.optimizer.param_groups[0]["fused"]
    for i, (n, f) in enumerate(((21, 7), (27, 13)), 1):
        rng = torch.Generator().manual_seed(i)
        x = torch.randn(2, n, f, generator=rng)
        y = torch.randint(0, 2, (2, n), generator=rng)
        batch = layer.Tensors(x, y[:, :14], y[:, 14:])
        row = model.update(
            batch,
            step=i,
            schedule=TableSchedule(
                columns=f, rows=65535, recompute=False, packed=True, pooled=True
            ),
        )
        assert row["count"] == 2
        assert row["grad_norm"] > 0
        assert row["loss"] > 0


def test_sweep_requires_observed_flash_backward_and_compilation(sizer: Any) -> None:
    train = import_module("graph_supply.step_training")
    records = {
        "aten::_flash_attention_forward",
        "aten::_flash_attention_backward",
        "CompiledFunction",
        "CompiledFunctionBackward",
        "aten::_fused_adamw_",
    }
    train.verify(records)
    for name in sorted(records):
        with pytest.raises(ValueError, match="proof"):
            train.verify(records - {name})
    with pytest.raises(ValueError, match="backend"):
        train.verify(records | {"aten::_scaled_dot_product_attention_math"})


@pytest.mark.parametrize("phase", ["sweep", "feeder"])
def test_harness_uses_one_capped_a100(sizer: Any, phase: str) -> None:
    budget = import_module("graph_supply.gpu_budget")
    plan = budget.resources(phase)
    assert plan["gpu"] == "A100-80GB"
    assert plan["cpu"][1] <= 64
    assert plan["max_containers"] == 1
    assert plan["retries"] == 0
    assert budget.maximum_usd(phase) < 2
    assert plan["timeout"] >= (900 if phase == "feeder" else 120)


def test_sweep_keeps_calibration_refusals_and_measures_all_shapes(sizer: Any) -> None:
    sweep = import_module("graph_supply.step_sweep")
    listed = sweep.shapes()
    assert {(1024, 64), (4096, 256), (4096, 512), (10240, 512), (25000, 512), (60000, 512)} <= set(
        listed
    )
    assert len(set(listed)) == len(listed)
    assert sweep.SECONDS == 120
    records: list[dict[str, Any]] = []

    def measure(p: Any) -> dict[str, Any]:
        if not records:
            raise sweep.torch.cuda.OutOfMemoryError("oversized calibration")
        return {"peak_gib": 68.5, "seconds": 0.5, "loss": 1.0, "grad_norm": 0.7}

    result = sweep.calibrate(1024, 64, True, measure, records.append)
    assert [r["status"] for r in records] == ["oom", "complete"]
    assert result.batch < records[0]["batch"]
    assert result.width == 64
    assert result.rows == 1024

    def always(p: Any) -> dict[str, Any]:
        raise sweep.torch.cuda.OutOfMemoryError("unavailable")

    with pytest.raises(RuntimeError, match="calibration"):
        sweep.calibrate(25000, 512, True, always, records.append)
    assert all(r["rows"] == 25000 for r in records[2:])
    assert all(r["status"] == "oom" for r in records[2:])


def test_timed_region_counts_real_table_work_and_includes_the_last_update(sizer: Any) -> None:
    sweep = import_module("graph_supply.step_sweep")
    records: list[dict[str, Any]] = []
    now = [0.0]

    def measure(i: int, p: Any, cls: bool) -> dict[str, Any]:
        now[0] += 31.0
        return dict(loss=0.5, grad_norm=2.0, peak_gib=68.0, count=p.batch, classification=cls)

    inputs = [(sizer.select(256, 16), True), (sizer.select(5000, 11), False)]
    result = sweep.measure(inputs, measure, records.append, clock=lambda: now[0])
    assert len(records) == 4
    assert [r["step"] for r in records] == [1, 2, 3, 4]
    assert result["seconds"] == 124
    assert result["mfu"] == pytest.approx(sum(r["flops"] for r in records) / (124 * 312e12))
    assert result["tables"] == 2 * sum(p.batch for p, _ in inputs)
