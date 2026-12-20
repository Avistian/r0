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


def test_masked_probe_keeps_three_whole_cycles_on_one_bounded_host(
    modules: tuple[Any, Any, Any],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import json

    budget, gpu, _ = modules
    cli = import_module("graph_supply.modal_a100")

    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail("unexpected launch")

    monkeypatch.setattr(cli.modal_cpu, "launch", forbidden)
    assert (
        cli.main(
            ["--phase", "masked", "--prior-ledger", "none", "--out", "none", "--upstream", "none"]
        )
        == 0
    )
    dry = json.loads(capsys.readouterr().out)
    limits = dry["resources"]
    assert Decimal(dry["usd"]) == Decimal("1.62744152")
    assert limits["cpu"] == [48, 48]
    assert limits["memory"] == [49152, 49152]
    assert limits["max_containers"] == 1
    assert limits["retries"] == 0
    assert limits["timeout"] == 640
    assert limits["gpu"] == "A100-80GB"
    assert limits["block_network"]
    assert limits["single_use_containers"]
    cases = gpu.cases("masked")
    series = gpu.relay.Series(cases)
    assert len(cases) == 3
    assert series.total == 30000
    for i, c in enumerate(cases):
        assert c == replace(
            gpu.cases("linked")[0],
            recipe="C128M6",
            workers=45,
            pages=96,
            seed=36760 + i,
            offset=budget.campaign.start(220_000 + i * 10_000),
        )
        assert sum(c.role(j)[0] == "equal" for j in range(c.count)) == 650
    assert all(128 <= g.rows <= 4096 and 2 <= g.width <= 512 for g in series.groups)


def test_qualified_masked_receipt_accounts_for_second_filter_and_rejected_masks(
    modules: tuple[Any, Any, Any],
) -> None:
    _, gpu, _ = modules
    report = import_module("graph_supply_audit.linked")
    obs = import_module("graph_supply.observation")
    forest = import_module("graph_supply.forest")
    source = gpu.cases("masked")[0]
    row = dict(
        group="history",
        mask_group="history",
        observation=obs.VERSION,
        observation_s=0.1,
        missing=True,
        prior_missing=False,
        mask=dict(mode="conditional", seed=3, rate=0.025),
        base_pvalue=0.001,
        pvalue=0.002,
        base_filter_s=0.02,
        filter_s=0.03,
        filter_version=forest.VERSION,
        base_oob="accepted",
        oob="accepted",
        status="accepted",
        masked_cells=2,
        width=5,
        wall=0.4,
    )
    other = dict(row, status="refused", reason="constant_after_mask")
    assert report.observations(source, {0: row}, [row, other]) == dict(
        prior_missing=0, random_masks=0, conditional_masks=1, refused_after_mask=1
    )
    for change in (
        dict(filter_version="old"),
        dict(base_oob="rejected"),
        dict(mask=None),
        dict(routing_engine="dense"),
        dict(routing_engine="dense", signal_version="old"),
    ):
        altered = dict(row, **change)
        with pytest.raises(ValueError, match="observation"):
            report.observations(source, {0: altered}, [altered])
    with pytest.raises(ValueError, match="observation"):
        report.observations(source, {0: row}, [row, dict(other, routing_engine="dense")])
    guarded = dict(
        row,
        rows=4096,
        classes=0,
        fit_rows=3072,
        routing_rows=2048,
        routing_engine="dense",
        signal_version=forest.SIGNAL_VERSION,
        signal=0.25,
    )
    assert report.observations(source, {0: guarded}, [guarded])["conditional_masks"] == 1
    with pytest.raises(ValueError, match="routing evidence"):
        report.observations(source, {0: guarded}, [dict(guarded, routing_rows=2049)])
    with pytest.raises(ValueError, match="unexpected masked"):
        report.observations(gpu.cases("linked")[0], {0: row}, [row])
