"""An actual batching measurement must include every whole, distinct training table."""

import sys
from importlib import import_module
from typing import Any

import pytest
import torch

from r0.modules import model


@pytest.fixture
def batches(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("graph_supply.batching")


@pytest.mark.parametrize("phase", ["batch4", "batch25", "batch60"])
def test_sweep_pays_for_and_measures_complete_batches(batches: Any, phase: str) -> None:
    gpu = import_module("graph_supply.gpu_budget")
    assert gpu.resources(phase)["gpu"] == "A100-80GB"
    assert 0 < float(gpu.maximum_usd(phase)) < 2
    cases = batches.cases(phase)
    assert {c.batch_size for c in cases} == {1, 2, 4}
    paired = [c for c in cases if c.column_tile]
    assert len({c.steps * c.batch_size for c in paired}) == 1
    assert {c.batch_size for c in paired} == {1, 2, 4}
    assert {c.rows for c in cases} == {{"batch4": 4096, "batch25": 25000, "batch60": 60000}[phase]}
    jobs = batches.requests(phase)
    assert len({j.address for j in jobs}) == 4
    for c in cases:
        assert c.width == 512
        assert c.pooled
        assert c.packed
        assert all(j.rows == c.rows and j.classes == 2 for j in jobs)
        assert c.steps >= 2
        assert c.warmup >= 1


def test_sweep_batches_preserve_boundaries_and_use_every_example(batches: Any) -> None:
    learner = import_module("graph_supply.learner")
    tags = torch.arange(4).reshape(4, 1)
    pool = learner.Tensors(tags[:, :, None].float(), tags, tags + 100)
    for size in (1, 2, 4):
        chosen = batches.split(pool, size)
        assert len(chosen) == 4 // size
        assert all(len(entry.support) == size for entry in chosen)
        for key in ("values", "support", "labels"):
            torch.testing.assert_close(
                torch.cat([getattr(b, key) for b in chosen]), getattr(pool, key)
            )
    with pytest.raises(ValueError, match="batch"):
        batches.split(pool, 3)


def test_batch_mfu_and_oom_count_real_tables_only(batches: Any) -> None:
    learner = import_module("graph_supply.learner")
    audit = import_module("graph_supply_audit.accelerator")
    stats: list[dict[str, float]] = []
    for n in (1, 2, 4):
        measured = [
            dict(count=n, classification=True, step=3, loss=0.25, grad_norm=2.3, seconds=0.77)
        ]
        result = learner.rates(measured, rows=4096, features=512, elapsed=0.80, wait=0, pooled=True)
        stats.append(result)
        audit.clock(measured, result, 4096, first=3, pooled=True, batch_size=n)
        with pytest.raises(ValueError, match="clock"):
            audit.clock(measured, result, 4096, first=3, pooled=True, batch_size=n + 1)
    assert [r["mfu"] / stats[0]["mfu"] for r in stats] == [1, 2, 4]
    case = batches.cases("batch4")[0]
    oom = dict(status="oom", reason="exhausted", peak_gib=75)
    record = audit.batch_record("batch4", case, oom, [])
    assert record["status"] == "oom"
    assert record["mfu_pct"] is None
    with pytest.raises(ValueError, match="oom"):
        audit.batch_record("batch4", case, {**oom, "tables_per_second": 0.92}, [])


def test_one_batch_of_four_matches_mean_of_four_independent_gradients(batches: Any) -> None:
    learner = import_module("graph_supply.learner")
    rng = torch.Generator().manual_seed(416)
    net = model.TabICLv2(
        model.TabICLv2Config(profile="cpu", task="classification", v2_layout=True),
        rng=rng,
    )
    x = torch.randn((4, 31, 17), generator=rng)
    y = torch.randint(0, 2, (4, 22), generator=rng)
    labels = torch.randint(0, 2, (4, 9), generator=rng)
    pool = learner.Tensors(x, y, labels)
    schedule = model.TableSchedule(5, 11, True, packed=True, pooled=True)
    derivatives: list[tuple[torch.Tensor, ...]] = []
    for size in (1, 4):
        losses: list[torch.Tensor] = []
        for item in batches.split(pool, size):
            raw = net.forward_prepared_tables(item.values, item.support, schedule=schedule)
            losses.append(learner.loss(raw, item.labels))
        derivatives.append(torch.autograd.grad(torch.stack(losses).mean(), list(net.parameters())))
    for a, b in zip(derivatives[0], derivatives[1], strict=True):
        torch.testing.assert_close(a, b, rtol=3e-5, atol=2e-6)


def test_audit_admits_old_batch_records_without_the_optional_grid_flag(batches: Any) -> None:
    audit = import_module("graph_supply_audit.accelerator")
    phase = "batch4"
    jobs = batches.requests(phase)
    proposals = [dict(status="accepted", **vars(j)) for j in jobs]
    events: list[dict[str, Any]] = []
    for case in batches.cases(phase):
        info: dict[str, Any] = {**vars(case)}
        info["classification_head"] = info.pop("classification")
        del info["bf16_grid"]
        events.append(dict(**info, status="oom", reason="deliberate", peak_gib=79.0))
    groups = {"proposal": proposals, "batch_size": events, "warmup": []}
    assert len(list(audit.batches(phase, groups))) == len(events)
    events[0]["bf16_grid"] = True
    with pytest.raises(ValueError, match="batch settings"):
        list(audit.batches(phase, groups))
    del events[0]["bf16_grid"]
    del events[0]["packed"]
    with pytest.raises(ValueError, match="batch settings"):
        list(audit.batches(phase, groups))
