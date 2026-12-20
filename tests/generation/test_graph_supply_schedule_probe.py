"""Future single-host checks use both specialists with the screened schedule."""

import json
import sys
from decimal import Decimal
from importlib import import_module
from typing import Any
from unittest.mock import Mock

import pytest


@pytest.fixture
def gpu(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("graph_supply.variable_gpu")


@pytest.mark.parametrize(
    ("stage", "cores", "count", "start", "seed", "pages"),
    [
        ("A", 54, 10000, 250_000, 36763, 96),
        ("B", 20, 2400, 49_057_200, 3671228, 48),
        ("C", 16, 1200, 49_879_600, 3671571, 48),
    ],
)
def test_probe_prices_two_connected_windows_with_current_admission_and_real_batch_policy(
    gpu: Any,
    stage: str,
    cores: int,
    count: int,
    start: int,
    seed: int,
    pages: int,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cli = import_module("graph_supply.modal_a100")
    policy = import_module("graph_supply.measured_batches")
    pool = import_module("graph_supply.variable_pool")
    budget = gpu.gpu_budget
    launch = Mock(side_effect=AssertionError)
    monkeypatch.setattr(cli.modal_cpu, "launch", launch)
    phase = "schedule" + stage
    assert (
        cli.main(
            ["--phase", phase, "--prior-ledger", "none", "--out", "none", "--upstream", "none"]
        )
        == 0
    )
    data = json.loads(capsys.readouterr().out)
    launch.assert_not_called()
    limits = data["resources"]
    assert Decimal(data["usd"]) == budget.maximum_usd(phase) < 2
    assert budget.optimizer(phase) == "adamw-fused"
    assert limits["cpu"] == [cores, cores]
    assert limits["memory"] == [49152, 49152]
    assert limits["max_containers"] == 1
    assert limits["retries"] == 0
    assert limits["gpu"] == "A100-80GB"
    assert limits["block_network"]
    assert limits["single_use_containers"]
    series = gpu.relay.Series(gpu.cases(phase))
    assert series.total == count * 2
    assert len(series.cases) == 2
    for i, c in enumerate(series.cases):
        assert c.seed == seed + i
        assert c.offset == budget.campaign.start(start + count * i)
        assert c.stage == stage
        assert c.calibrated
        assert c.workers + (3 if stage == "A" else 4) == cores
        assert c.batch_version == policy.VERSION
        assert c.pages == pages
        assert pool.supports_pages(c, pages)
        roles = [c.role(k) for k in range(c.count)]
        if stage == "A":
            assert isinstance(c, policy.Screened)
            assert c.recipe == "C128M6"
            assert sum(g == "equal" for g, _, _ in roles) == 650
        else:
            assert isinstance(c, policy.Balanced)
            assert all(g != "equal" for g, _, _ in roles)
            assert sum(tag == "rare" for _, _, tag in roles) == pytest.approx(
                c.count * 63 / 200 * 1680 / 2950, abs=1
            )
    assert all(len(g.slots) <= series.cases[0].capacity(g.rows, g.width) for g in series.groups)


def test_all_screened_attempts_include_a_disposition_even_when_superseded(gpu: Any) -> None:
    study = import_module("graph_supply_audit.linked")
    case = gpu.cases("scheduleA")[0]
    raw = dict(
        group="equal",
        rows=128,
        classes=2,
        quality_version=case.quality_version,
        status="refused",
        raw_status="refused",
        reason="unpredictable",
        screen="not_scored",
    )
    skip = dict(
        raw,
        reason="screen_simple",
        raw_status="accepted",
        oob="accepted",
        screen="simple",
        confirmation=True,
        shuffled=0.1,
        shortcut_s=0.02,
        filter_version=gpu.forest.VERSION,
    )
    keep = dict(skip, status="accepted", screen="retained", group="typed")
    for field in ("reason", "confirmation", "shuffled"):
        keep.pop(field)
    goals = study.policies(case, [raw, keep], [skip])
    assert goals["screen_simple"] == 1
    assert goals["screen_two_level"] == 0
    assert goals["screen_checked"] == 2
    for field, v in [
        ("filter_version", "other"),
        ("quality_version", "other"),
        ("screen", "retained"),
        ("confirmation", None),
        ("shuffled", float("nan")),
    ]:
        with pytest.raises(ValueError, match="screen|filter|selection"):
            study.policies(case, [raw, keep], [dict(skip, **{field: v})])


@pytest.mark.parametrize("stage", list("BC"))
def test_balanced_diagnostic_requires_routing_filter_and_fresh_graph_proof(
    gpu: Any, stage: str
) -> None:
    study = import_module("graph_supply_audit.linked")
    case = gpu.cases("schedule" + stage)[0]
    row = dict(
        group="nine-wide",
        classes=0,
        status="accepted",
        oob="accepted",
        rows=case.cap,
        filter_version=gpu.forest.VERSION,
        signal_version=gpu.forest.SIGNAL_VERSION,
        routing_engine="dense",
        routing_rows=2048,
        signal=0.5,
    )
    assert study.policies(case, [row], []) == {}
    for field, v in [
        ("filter_version", "old"),
        ("signal_version", "old"),
        ("routing_rows", 4097),
        ("signal", None),
        ("part", 1),
        ("observation", "foreign"),
    ]:
        with pytest.raises(ValueError, match="filter|routing|graph-only"):
            study.policies(case, [dict(row, **{field: v})], [])
    with pytest.raises(ValueError, match="graph-only"):
        study.policies(case, [row], [row])
