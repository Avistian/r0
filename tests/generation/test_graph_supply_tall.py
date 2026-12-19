"""True-size graph-only trials above the Equal-weight training envelope."""

import sys
from collections import Counter
from dataclasses import replace
from importlib import import_module
from typing import Any

import pytest


@pytest.fixture
def pool(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("graph_supply.variable_pool")


@pytest.mark.parametrize(
    ("phase", "stage", "limit", "count"),
    [("long25", "B", 25000, 2400), ("long60", "C", 60000, 1200)],
)
def test_graph_inventory_is_preserved_in_true_width_batches(
    pool: Any, phase: str, stage: str, limit: int, count: int
) -> None:
    case = pool.configuration(phase)
    assert case.stage == stage
    assert case.cap == limit
    assert case.count == count
    groups = case.series()
    assert groups == case.series()
    assert sorted(k for g in groups for k in g.slots) == list(range(count))
    assert len({g.width for g in groups}) > 30
    assert len({g.rows for g in groups}) > 60
    assert all(400 <= g.rows <= limit and 1 <= g.width <= 512 for g in groups)
    assert any(g.rows <= 4096 for g in groups)
    assert any(g.rows > 0.9 * limit for g in groups)
    roles = Counter(case.role(k)[0] for k in range(count))
    per_200 = dict(typed=75, native=42, history=42)
    per_200["nine-wide"] = 41
    assert roles == {name: n * (count // 200) for name, n in per_200.items()}
    for group in groups:
        assert len({bool(case.role(s)[1]) for s in group.slots}) == 1
        assert list(group.slots) == [
            b.slots[0] for b in pool.variable.bundles(group, role=case.role)
        ]
        spec = case.schedule(group)
        assert spec.batch == len(group.slots)
        assert spec.peak_gib <= 72
        assert spec.rows == group.rows
        assert spec.width == group.width
    budget = import_module("graph_supply.gpu_budget")
    assert budget.maximum_usd(phase) < 2
    assert case.workers < budget.resources(phase)["cpu"][1] <= 64


def test_tall_storage_fits_a_full_pair_and_addresses_are_still_graph_only(pool: Any) -> None:
    case = pool.configuration("long60")
    role = case.role
    group = pool.variable.Group(60000, 512, (0, 1))
    with pool.backing(case) as f, pool.Pages(case, f.fileno()) as pages:
        arrays = pages.views(0, 60000, 512, 2, 0)
        assert arrays[0].shape == (2, 60000, 512)
        assert arrays[1].shape == (2, 48000)
        assert arrays[2].shape == (2, 12000)
        assert sum(a.nbytes for a in arrays) <= case.page_bytes
        with pytest.raises(ValueError, match="capacity"):
            pages.views(1, 60000, 512, 3, 0)
    assert case.schedule(group).recompute
    assert case.schedule(group).batch == 2
    slot = next(i for i in range(200) if pool.strata.role(i)[0] == "equal")
    task = pool.variable.issue(slot, 900, case.count, case.offset, 0, None, role=role)
    assert task.group == role(slot)[0]
    assert task.group != "equal"
    assert task.address >= 10**9
    with pytest.raises(ValueError, match="long stage"):
        replace(case, cap=4096)


def test_balance_the_actual_60k_guard_failure_without_changing_token_counts(
    pool: Any,
) -> None:
    case = pool.configuration("long60")
    groups = case.series()
    g = groups[124]
    assert (g.rows, g.width, len(g.slots)) == (33225, 26, 2)
    old = case.schedule(g)
    assert old.row_tile == 65535
    assert old.balanced().row_tile == 33225
    for group in groups:
        chosen = case.schedule(group)
        plan = chosen.balanced()
        n = group.rows * len(group.slots)
        count = 1 + (n - 1) // plan.row_tile
        tail = n - plan.row_tile * (count - 1)
        assert count == 1 + (n - 1) // chosen.row_tile
        assert plan.row_tile <= chosen.row_tile
        assert 0 <= plan.row_tile - tail < count
        assert tail * (plan.width + 4) >= 40960
        assert replace(plan, row_tile=chosen.row_tile) == chosen


@pytest.mark.parametrize("classification", [False, True])
@pytest.mark.parametrize("recompute", [True, False])
def test_balancing_preserves_every_prediction_and_gradient(
    pool: Any, classification: bool, recompute: bool
) -> None:
    import torch

    from r0.modules.model import TabICLv2, TabICLv2Config, TableSchedule

    rng = torch.Generator().manual_seed(1514)
    cfg = TabICLv2Config(
        profile="cpu", task="classification" if classification else "regression", v2_layout=True
    )
    net = TabICLv2(cfg, rng=rng)
    x = torch.randn(2, 33, 26, generator=rng, requires_grad=True)
    support = (
        torch.randint(0, 5, (2, 24), generator=rng)
        if classification
        else torch.randn(2, 24, generator=rng)
    )
    schedule = pool.step_schedule.Plan(33, 26, 2, 26, 65, recompute)
    assert schedule.balanced().row_tile == 33

    def forward(spec: Any) -> Any:
        return net.forward_prepared_tables(
            x,
            support,
            schedule=TableSchedule(
                columns=spec.columns,
                rows=spec.row_tile,
                recompute=recompute,
                pooled=True,
                packed=True,
            ),
        )

    reference = forward(schedule)
    actual = forward(schedule.balanced())
    probe = torch.randn(reference.shape, generator=rng)
    params = [x, *net.parameters()]
    before = torch.autograd.grad((reference * probe).sum(), params)
    after = torch.autograd.grad((actual * probe).sum(), params)
    torch.testing.assert_close(actual, reference, atol=2e-6, rtol=3e-5)
    for a, b in zip(after, before, strict=True):
        torch.testing.assert_close(a, b, atol=2e-4, rtol=2e-4)
