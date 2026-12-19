"""Variable-size qualification uses independent shapes and charges both heads."""

import sys
from importlib import import_module
from typing import Any

import pytest
import torch


@pytest.fixture
def sizes(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("graph_supply.sizes")


def test_a100_shape_ladder_covers_the_caps_and_honors_memory(sizes: Any) -> None:
    gpu = import_module("graph_supply.gpu_budget")
    assert float(gpu.maximum_usd("sizes")) < 2
    assert float(gpu.maximum_usd("lengths")) < 2
    short = sizes.cases("sizes")
    long = sizes.cases("lengths")
    assert len({c.name for c in short + long}) == len(short) + len(long)
    assert all(c.rows <= 4096 for c in short)
    assert all(4096 < c.rows <= 60000 for c in long)
    for r in short + long:
        assert r.tiled
        assert r.bf16_grid
        assert r.packed
        assert r.pooled
        assert r.batch_size >= 1
        assert r.batch_size <= 256
        if r.batch_size > 1:
            assert r.rows * r.batch_size <= 45000
            assert r.rows * r.width * r.batch_size <= 1_800_000
        else:
            assert r.column_tile is not None or r.rows * r.width <= 2_100_000
        assert (r.rows, r.width, not r.classification) in {
            (q.rows, q.width, q.classification) for q in short + long
        }
    assert max(r.batch_size for r in short) >= 128
    assert all(r.steps >= 2 for r in short + long)


@pytest.mark.parametrize("classification", [True, False])
def test_shape_inputs_are_reproducible_independent_and_split(
    sizes: Any, classification: bool
) -> None:
    c = next(
        r for r in sizes.cases("sizes") if r.classification == classification and r.batch_size > 1
    )
    torch_rng = torch.random.get_rng_state()
    batch = sizes.inputs(c, torch.device("cpu"))
    again = sizes.inputs(c, torch.device("cpu"))
    assert torch.equal(torch_rng, torch.random.get_rng_state())
    assert torch.equal(batch.values, again.values)
    assert not torch.equal(batch.values[0], batch.values[1])
    assert batch.values.shape == (c.batch_size, c.rows, c.width)
    assert batch.support.shape == (c.batch_size, c.rows * 3 // 4)
    assert batch.labels.shape == (c.batch_size, c.rows - c.rows * 3 // 4)
    assert (
        batch.support.dtype
        == batch.labels.dtype
        == (torch.int64 if classification else torch.float32)
    )
    assert batch.labels.untyped_storage().data_ptr() != batch.support.untyped_storage().data_ptr()


def test_audit_variable_case_charges_the_true_width_and_keeps_oom(
    sizes: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    audit = import_module("graph_supply_audit.sizes")
    clocks = import_module("graph_supply_audit.accelerator")
    cases = sizes.cases("sizes")[:2]

    def short(phase: str) -> list[Any]:
        return cases

    monkeypatch.setattr(sizes, "cases", short)
    failed, c = cases

    def shape(spec: Any) -> dict[str, Any]:
        return dict(
            name=spec.name,
            rows=spec.rows,
            features=spec.width,
            batch_size=spec.batch_size,
            peak_gib=30.0,
        )

    records = [
        dict(
            count=c.batch_size,
            classification=c.classification,
            step=i + 2,
            seconds=0.1,
            loss=0.6,
            grad_norm=2.0,
        )
        for i in range(c.steps)
    ]
    speed = sizes.learner.rates(
        records, rows=c.rows, features=c.width, elapsed=c.steps * 0.1 + 0.01, wait=0, pooled=True
    )
    measured = dict(**shape(c), status="complete", updates=records, **speed)
    groups = dict(
        shape=[dict(**shape(failed), status="oom"), measured],
        warmup=[dict(name=c.name, count=c.batch_size, step=1, classification=c.classification)],
    )
    output = list(audit.results("sizes", groups, clocks.clock))
    assert output[0].keys() == output[1].keys()
    assert output[0]["status"] == "oom"
    assert output[1]["mfu"] == speed["mfu"]
    measured["mfu"] *= 2
    with pytest.raises(ValueError, match="work"):
        list(audit.results("sizes", groups, clocks.clock))


def test_short_wide_retries_keep_the_shape_and_halve_only_the_physical_batch(sizes: Any) -> None:
    original = {
        (c.rows, c.width, c.classification): c
        for c in sizes.cases("sizes")
        if c.rows == 92 and c.width >= 93
    }
    coverage = sizes.cases("coverage")
    retry = [c for c in coverage if c.rows <= 4096]
    assert len(coverage) == len(sizes.cases("lengths")) + 6
    assert len(retry) == 6
    assert import_module("graph_supply.gpu_budget").maximum_usd("coverage") < 2
    for c in retry:
        old = original.pop((c.rows, c.width, c.classification))
        assert old.batch_size // 2 == c.batch_size
        assert c.name != old.name
    assert not original
