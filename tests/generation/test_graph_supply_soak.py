"""Audit what reached the CPU sink without retaining whole table buffers."""

import gzip
import json
import sys
from dataclasses import replace
from importlib import import_module
from pathlib import Path
from typing import Any

import pytest


@pytest.fixture
def study(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("graph_supply_audit.soak")


def test_cpu_pool_size_does_not_change_the_planned_shapes(study: Any) -> None:
    layout = study.curriculum.Layout((49_057_200, 822_400, 120_400), 3670001)
    first = next(layout.chains(3))
    records: list[dict[str, Any]] = []
    for w in first:
        c = w.case(recipe="C128")
        records.append(
            dict(
                first=w.first, workers=c.workers, shape_sha256=w.identity(c.series(), recipe="C128")
            )
        )
    run = study.validate(records, 5, 96)
    assert run.total == 120000
    assert [c.workers for c in run.cases] == [5] * 3
    assert [c.pages for c in run.cases] == [96] * 3
    assert run.ends == [305, 624, 940]
    records[0]["shape_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="unmatched input plan"):
        study.validate(records, 5, 96)
    with pytest.raises(ValueError, match="resource envelope"):
        study.validate(records, 64, 96)


def test_wrong_delivery_fails_before_emitting_the_summary(study: Any, tmp_path: Path) -> None:
    case = replace(study.pool.cases("linked")[0], count=200, workers=2)
    series = study.relay.Series((case,))
    path = tmp_path / "events.gz"
    with gzip.open(path, "wt") as stream:
        for i, g in enumerate(series.groups):
            print(
                json.dumps(
                    dict(
                        section="update",
                        gid=i,
                        slots=g.slots,
                        addresses=[],
                        input_sha256="b" * 64,
                        elapsed=2 * i,
                    )
                ),
                file=stream,
            )
    with pytest.raises(ValueError, match="inventory"):
        study.audit(series, path, tmp_path)
    assert not (tmp_path / "cpu-supply.csv").exists()


def test_only_small_pages_may_use_a_96_batch_buffer(study: Any) -> None:
    original = study.pool.cases("linked")[0]
    assert original.pages == 64
    enlarged = replace(original, pages=96)
    with study.pool.backing(enlarged) as data, study.pool.Pages(enlarged, data.fileno()) as pages:
        assert len(pages.memory) == 1536 << 20
        values, _, _ = pages.views(95, 128, 64, 2, 2)
        values.fill(1)
        assert values.sum() == 128 * 64 * 2
    for invalid in (
        replace(enlarged, pages=97),
        replace(study.pool.configuration("long25"), pages=96),
        replace(study.pool.configuration("long60"), pages=96),
    ):
        with pytest.raises(ValueError, match="staging pages"), study.pool.backing(invalid):
            pytest.fail("unbounded staging")


def test_one_complete_observation_cycle_has_a_control_and_an_augmented_arm(study: Any) -> None:
    base = study.cycle("C128", 2, 96)
    masked = study.cycle("C128M6", 2, 96)
    assert masked.total == base.total == 10000
    assert len(base.cases) == len(masked.cases) == 1
    assert masked.cases[0] == replace(base.cases[0], recipe="C128M6")
    assert masked.cases[0].seed == 36750
    assert min(g.width for g in masked.groups) >= 2
    with pytest.raises(ValueError, match="cycle"):
        study.cycle("C128", 64, 96)


def test_single_window_grants_need_no_explicit_index(study: Any) -> None:
    assert study.grant_index({"section": "grant"}, 1) == 0
    assert study.grant_index({"section": "grant", "segment": 1}, 3) == 1
    for invalid in ({}, {"segment": -1}, {"segment": True}, {"segment": 3}):
        with pytest.raises(ValueError, match="segment"):
            study.grant_index(invalid, 3)


def test_every_accepted_mask_needs_its_own_filter_decision(study: Any) -> None:
    record = dict(
        group="history",
        slot=0,
        status="accepted",
        observation=study.obs.VERSION,
        observation_s=0.1,
        mask_group="history",
        mask=dict(mode="conditional", rate=0.025, seed=36),
        prior_missing=False,
        missing=True,
        masked_cells=21,
        base_oob="accepted",
        oob="accepted",
        base_pvalue=0.008,
        pvalue=0.02,
        base_filter_s=0.01,
        filter_s=0.02,
        active=2,
        width=3,
    )
    study.check_observation(record)
    for invalid in (
        dict(observation=None),
        dict(missing=False),
        dict(base_oob="refused"),
        dict(oob="refused"),
        dict(mask_group="supplement"),
        dict(masked_cells=0),
        dict(mask=None),
        dict(mask=dict(mode="conditional", rate=0.03, seed=36)),
    ):
        with pytest.raises(ValueError, match="observation"):
            study.check_observation(record | invalid)


def test_repeat_preserves_actual_refusals_and_batches_but_allows_other_workers(
    study: Any, tmp_path: Path
) -> None:
    first = tmp_path / "first.gz"
    attempt = dict(
        section="attempt",
        gid=0,
        slot=1,
        attempt=0,
        address=91,
        status="refused",
        reason="unpredictable",
        worker=1,
        filter_s=0.1,
        wall=0.2,
        pvalue=0.14,
    )
    used = dict(attempt, attempt=1, address=92, status="accepted", reason=None, pvalue=0.01)
    batch = dict(section="update", gid=0, slots=[1], addresses=[92], input_sha256="b" * 64)

    def write(path: Path, rows: list[dict[str, Any]]) -> Path:
        with gzip.open(path, "wt") as stream:
            for row in rows:
                print(json.dumps(row), file=stream)
        return path

    write(first, [attempt, used, batch])
    ok = write(tmp_path / "ok.gz", [dict(attempt, worker=0, wall=0.3, filter_s=0.2), used, batch])
    result = study.compare(first, ok)
    assert result["tables"] == 1
    assert result["proposals"] == 2
    next_batch = dict(batch, gid=1, slots=[2], addresses=[93])
    with pytest.raises(ValueError, match="order"):
        study.compare(
            write(tmp_path / "ordered.gz", [attempt, used, batch, next_batch]),
            write(tmp_path / "reversed.gz", [attempt, used, next_batch, batch]),
        )
    with pytest.raises(ValueError, match="proposal outcomes"):
        study.compare(
            first, write(tmp_path / "reject.gz", [dict(attempt, pvalue=0.13), used, batch])
        )
    with pytest.raises(ValueError, match="prepared batches"):
        study.compare(
            first, write(tmp_path / "batch.gz", [attempt, used, dict(batch, input_sha256="a" * 64)])
        )


def test_full_windows_are_bound_to_the_masked_plan(study: Any) -> None:
    layout = study.curriculum.Layout((49_057_200, 822_400, 120_400), 3670001)
    first = next(layout.chains(3))
    records: list[dict[str, Any]] = []
    for w in first:
        c = w.case(recipe="C128M6")
        records.append(
            dict(
                first=w.first,
                workers=c.workers,
                shape_sha256=w.identity(c.series(), recipe="C128M6"),
            )
        )
    run = study.validate(records, 5, 96, recipe="C128M6")
    assert run.total == 120_000
    assert [c.recipe for c in run.cases] == ["C128M6"] * 3
    assert min(g.width for g in run.groups) >= 2
    with pytest.raises(ValueError, match="unmatched input plan"):
        study.validate(records, 5, 96)
    with pytest.raises(ValueError, match="recipe"):
        study.validate(records, 5, 96, recipe="unmeasured")


def test_case_screen_is_bound_to_its_own_plan_and_receipts(study: Any, tmp_path: Path) -> None:
    layout = study.curriculum.Layout((49_057_200, 822_400, 120_400), 3670001)
    records: list[dict[str, Any]] = []
    opts = dict(recipe="C128M6", screened=True, measured=True)
    for window in next(layout.chains(3)):
        case = window.case(**opts)
        records.append(
            dict(
                first=window.first,
                workers=case.workers,
                shape_sha256=window.identity(case.series(), **opts),
            )
        )
    series = study.validate(records, 5, 96, **opts)
    assert series.total == 120000
    assert {case.quality_version for case in series.cases} == {"support-screen-367-v1"}
    for keyword in ("screened", "measured"):
        with pytest.raises(ValueError, match="unmatched input plan"):
            study.validate(records, 5, 96, **dict(opts, **{keyword: False}))
    for kind in ("attempt", "extra-attempt"):
        trace = tmp_path / (kind + ".gz")
        with gzip.open(trace, "xt") as stream:
            print(json.dumps(dict(section=kind, gid=0, status="accepted")), file=stream)
        with pytest.raises(ValueError, match="screen"):
            study.audit(series, trace, tmp_path)
    assert not (tmp_path / "cpu-supply.csv").exists()


@pytest.mark.parametrize("balanced", [True, False])
@pytest.mark.parametrize("kind", ["attempt", "extra-attempt"])
def test_long_stages_require_routing_evidence_even_with_no_support_screen(
    study: Any, tmp_path: Path, balanced: bool, kind: str
) -> None:
    w = study.curriculum.Window(1, "C", 49_879_600, 200, 3)
    case = w.case(recipe="C128M6", balanced=balanced)
    series = study.relay.Series((case,))
    for trial, outcome in enumerate(
        (
            dict(status="accepted"),
            dict(status="refused", reason="unpredictable", fit_rows=4096),
            dict(
                status="refused",
                reason="unpredictable",
                signal_version=study.forest.SIGNAL_VERSION,
                signal=0.3,
                routing_engine="dense",
                routing_rows=60000,
            ),
        )
    ):
        trace = tmp_path / f"case{trial}.gz"
        with gzip.open(trace, "xt") as stream:
            print(
                json.dumps(
                    dict(section=kind, gid=0, group="nine-wide", classes=0, rows=60000, **outcome)
                ),
                file=stream,
            )
        with pytest.raises(ValueError, match="routing"):
            study.audit(series, trace, tmp_path)
    assert not (tmp_path / "cpu-supply.csv").exists()


def test_reference_audit_binds_original_workers_and_depth(study: Any, tmp_path: Path) -> None:
    chosen = study.cycle("C128", 2, 64)
    case = chosen.cases[0]
    old = tmp_path / "supply.jsonl.gz"
    record = dict(
        index=0,
        workers=6,
        pages=96,
        tables=case.count,
        groups=len(chosen.groups),
        offset=case.offset,
        seed=case.seed,
    )

    def write(row: dict[str, Any]) -> None:
        (tmp_path / "cpu-supply.csv").write_text(
            ",".join(row) + "\n" + ",".join(map(str, row.values())) + "\n"
        )

    write(record)
    original = study.reference_series(chosen, old)
    assert original.cases == (replace(case, workers=6, pages=96),)
    assert chosen.cases[0].workers == 2
    for bad in (
        dict(workers=62),
        dict(seed=42),
        dict(index=1),
        dict(pages=256),
        dict(tables=10001),
    ):
        write(dict(record, **bad))
        with pytest.raises(ValueError, match="reference|allocation|staging pages"):
            study.reference_series(chosen, old)
