"""An A100 probe can pay for warmup once across independent training windows."""

import sys
from dataclasses import replace
from decimal import Decimal
from importlib import import_module
from typing import Any

import pytest


@pytest.fixture
def modules(monkeypatch: pytest.MonkeyPatch) -> tuple[Any, Any, Any]:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return (
        import_module("graph_supply.gpu_budget"),
        import_module("graph_supply.variable_gpu"),
        import_module("graph_supply_audit.variable"),
    )


def test_reduced_host_has_one_device_and_two_separate_predeclared_ranges(
    modules: tuple[Any, Any, Any],
) -> None:
    budget, gpu, _ = modules
    opts = budget.resources("linked")
    assert opts["max_containers"] == 1
    assert opts["retries"] == 0
    assert opts["cpu"] == (56, 56)
    assert opts["memory"] == (49152, 49152)
    assert opts["gpu"] == "A100-80GB"
    assert opts["timeout"] == 240
    assert budget.maximum_usd("linked") == Decimal("1.08501112") < Decimal("1.09172296")
    case, other = gpu.cases("linked")
    assert case.workers == 53
    assert case.recipe == "C128"
    assert case.count == 10000
    assert case.offset == budget.campaign.start(200000)
    assert other == replace(case, count=2000, seed=36751, offset=budget.campaign.start(210000))
    series = gpu.relay.Series((case, other))
    assert series.total == 12000
    assert len(series.groups) == 104
    assert min(g.rows for g in series.groups) >= 128
    assert gpu.cases("contextA") == (gpu.configuration("contextA"),)
    assert gpu.configuration("contextA").recipe == "C1024"


def test_reconcile_the_independent_clocks_but_keep_the_learner_running(
    modules: tuple[Any, Any, Any],
) -> None:
    _, gpu, audit = modules
    case, other = gpu.cases("linked")
    chain = gpu.relay.Series((case, other))
    updates: list[dict[str, Any]] = []
    totals = {True: 2, False: 2}
    for c in chain.cases:
        left = {
            label: sum(bool(c.role(g.slots[0])[1]) == label for g in c.series()) for label in totals
        }
        count = {True: 0, False: 0}
        for g in c.series():
            key = bool(c.role(g.slots[0])[1])
            count[key] += len(g.slots)
            left[key] -= 1
            step = count[key] >= 128 or not left[key]
            totals[key] += int(step)
            updates.append(
                dict(
                    gid=len(updates),
                    classification=key,
                    rows=g.rows,
                    width=g.width,
                    count=len(g.slots),
                    loss=0.25,
                    window=count[key],
                    optimizer_step=totals[key],
                    stepped=step,
                    grad_norm=0.5 if step else None,
                )
            )
            if step:
                count[key] = 0
    n = sum(totals.values()) - 4
    stats = audit.training(chain, updates, n)
    assert stats["cells"] == sum(g.rows * g.width * len(g.slots) for g in chain.groups)
    assert stats["scheduled"] > 0
    cut = int(chain.ends[0])
    with pytest.raises(ValueError, match="optimizer counter"):
        audit.training(
            chain, [*updates[:cut], dict(updates[cut], optimizer_step=2), *updates[cut + 1 :]], n
        )
    with pytest.raises(ValueError, match="window boundary"):
        audit.training(
            chain, [*updates[: cut - 1], updates[cut], updates[cut - 1], *updates[cut + 1 :]], n
        )
    with pytest.raises(ValueError, match="incorrect window boundary"):
        audit.training(
            chain, [*updates[: cut - 1], dict(updates[cut - 1], stepped=False), *updates[cut:]], n
        )


def test_repeated_slot_ids_cannot_consume_a_different_windows_addresses(
    modules: tuple[Any, Any, Any],
) -> None:
    _, gpu, audit = modules
    report = import_module("graph_supply_audit.linked")
    primary = replace(gpu.cases("linked")[0], count=200)
    secondary = replace(primary, seed=36751, offset=primary.offset + 200 * 42)
    series = gpu.relay.Series((primary, secondary))
    events: dict[str, list[dict[str, Any]]] = {
        k: [] for k in ("attempt", "extra-attempt", "grant", "buffer", "update")
    }
    events["cold"] = [dict(start=0.0)]
    for gid, g in enumerate(series.groups):
        c = series.cases[series.index(gid)]
        events["buffer"].append(dict(ready=list(range(gid, len(series.groups)))))
        addresses: dict[int, int] = {}
        for bundle in c.bundles(g):
            previous = None
            for slot in bundle.slots:
                work = gpu.variable.issue(slot, g.rows, c.count, c.offset, 0, previous)
                row = dict(
                    gid=gid,
                    worker=0,
                    attempt=0,
                    width=g.width,
                    status="accepted",
                    oob="accepted",
                    pvalue=0.0,
                    cpu=1.0,
                    wall=1.0,
                    active=g.width,
                    fit_rows=audit.demand.context_size(g.rows),
                    family="control" if work.group == "equal" else "graph_scm",
                    **vars(work),
                )
                if hasattr(work, "balance"):
                    lo, hi = audit.strata.bounds(row["fit_rows"])
                    row.update(
                        selected=work.balance, min_class=lo if work.balance == "rare" else hi + 1
                    )
                events["attempt"].append(row)
                addresses[slot] = work.address
                previous = row
        events["update"].append(
            dict(
                section="update",
                input_sha256=f"{gid:064x}",
                gid=gid,
                addresses=[addresses[i] for i in g.slots],
                slots=g.slots,
                finished=gid + 1.0,
                wait_s=0.1,
                stepped=True,
            )
        )
    a, b = report.windows(series, events)
    assert a["next_ready_before_last"] == b["ready_at_dispatch"] == 200
    assert a["equal"] == b["equal"] == 13
    assert a["wait_pct"] == pytest.approx(10.0)
    events["update"][-1]["addresses"][0] = events["update"][0]["addresses"][0]
    with pytest.raises(ValueError, match="wrong window or address"):
        list(report.windows(series, events))
