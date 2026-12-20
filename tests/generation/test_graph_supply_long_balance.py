"""Preserve the typed binary split on B and C without changing the learner workload."""

import sys
from dataclasses import asdict, replace
from importlib import import_module
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest


@pytest.fixture
def study(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("graph_supply_audit.later")


@pytest.mark.parametrize(("stage", "first", "size"), [("B", 49057200, 2400), ("C", 49879600, 1200)])
def test_typed_quota_tracks_every_two_hundred_slots_without_rounding_drift(
    study: Any, stage: str, first: int, size: int
) -> None:
    layout = study.Layout((49_057_200, 822_400, 120_400), 3670001)
    records = [
        study.curriculum.measure(layout.at(first + j * size), recipe="C128M6") for j in range(3)
    ]
    before = study.series(records, stage, 3)
    after = study.series(records, stage, 3, balanced=True)
    assert before.groups == after.groups
    assert before.ends == after.ends
    typed = 0
    rare = 0
    for old, new in zip(before.cases, after.cases, strict=True):
        assert old.offset == new.offset
        assert old.seed == new.seed
        for slot in range(size):
            group, k, tag = new.role(slot)
            assert old.role(slot) == (group, k, None)
            if (group, k) != ("typed", 2):
                assert tag is None
            else:
                typed += 1
                assert tag in ("rare", "other")
                rare += int(tag == "rare")
            # Independent #426 targets. A partial interval can round both endpoints.
            if (slot + 1) % 200 == 0:
                assert abs(2950 * rare - 1680 * typed) < 2950
        assert all(len(b.slots) == 1 for g in new.series() for b in new.bundles(g))
    assert typed == 3 * size * 63 // 200
    assert [r["rare"] for r in records] == [0] * 3
    with pytest.raises(ValueError, match="aligned"):
        replace(after.cases[0], offset=after.cases[0].offset + 1).role(0)


def test_long_balance_uses_only_the_first_4096_labels_and_verifies_each_draw(study: Any) -> None:
    # Construct already admitted records. No tall allocations are needed for the auditor.
    audit = import_module("graph_supply_audit.variable")
    source = import_module("graph_supply.variable")
    case = study.variable_pool.BalancedTall(1, count=200, cap=60000, offset=2**31)
    g = source.Group(60000, 10, tuple(range(200)))
    rows: list[dict[str, Any]] = []
    for slot in g.slots:
        job = source.issue(slot, g.rows, case.count, case.offset, 0, None, role=case.role)
        item = dict(
            asdict(job),
            gid=0,
            worker=0,
            cpu=0.1,
            wall=0.1,
            attempt=0,
            width=10,
            active=10,
            family="graph_scm",
            status="accepted",
            oob="accepted",
            fit_rows=4096,
            pvalue=0.0,
        )
        balance = case.role(slot)[2]
        if balance:
            item.update(min_class=816 if balance == "rare" else 817, selected=balance)
        rows.append(item)
    _, stats = audit.inventory(case, [g], rows)
    assert stats["distinct_graphs"] == 200
    assert stats["reused"] == 0
    rare = next(r for r in rows if r.get("balance") == "rare")
    for invalid in (0, 42, 817, 2049):
        rare["min_class"] = invalid
        with pytest.raises(ValueError, match="balance"):
            audit.inventory(case, [g], rows)
    rare["min_class"] = 43
    audit.inventory(case, [g], rows)
    other = next(r for r in rows if r.get("balance") == "other")
    other["min_class"] = 2049
    with pytest.raises(ValueError, match="balance"):
        audit.inventory(case, [g], rows)


def test_a_separate_receipt_binds_long_balance_to_the_original_shapes(
    study: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    layout = study.Layout((49_057_200, 822_400, 120_400), 3670001)
    w = layout.at(49_057_200)
    record = study.curriculum.measure(w, recipe="C128M6")
    monkeypatch.setattr(study.window_budget, "inventory", Mock(return_value={"B": [record]}))
    monkeypatch.setattr(study.window_budget, "inputs", Mock(return_value=(None, {"B": record})))
    old, unchanged = study.selected(None, None, "B", "initial", 3)
    new, rows = study.selected(None, None, "B", "initial", 3, balanced=True)
    again, more = study.selected(None, None, "B", "initial", 1, balanced=True)
    assert record["rare"] == 0
    assert unchanged == [record]
    assert old.groups == new.groups == again.groups
    assert rows == more
    assert rows[0]["rare"] == sum(new.cases[0].role(i)[2] == "rare" for i in range(w.count))
    assert rows[0]["balance_version"] == "graph-supply-long-balance-v1"
    assert len(rows[0]["balance_sha256"]) == 64
    assert rows[0]["balance_sha256"] != record["shape_sha256"]
    assert rows[0]["shape_sha256"] == record["shape_sha256"]


def test_balanced_clocks_require_the_new_policy_on_all_local_inputs(
    study: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import csv

    pace = import_module("graph_supply_audit.later_wait")
    cost = import_module("graph_supply_audit.schedule_cost")
    actual = dict(stage="B", phase="long25", workers=16, tables=2400, mfu_pct=16)
    monkeypatch.setattr(pace, "reference", Mock(return_value=(actual, [])))
    local = Mock(return_value=[])
    monkeypatch.setattr(pace, "local", local)
    clock = dict(
        workload="original",
        stage="B",
        workers="16",
        tables="2400",
        actual_wait_pct=".2",
        target_pct="",
    )
    monkeypatch.setattr(pace, "replay", Mock(return_value=[clock]))
    monkeypatch.setattr(pace, "grid", Mock(return_value=[dict(target_pct=30, service_stress=1)]))
    monkeypatch.setattr(pace, "preferred", Mock(return_value=dict(ok=True)))
    paths: list[Path] = []
    for i in range(3):
        src = tmp_path / str(i)
        src.mkdir()
        (src / "supply.jsonl.gz").write_bytes(bytes([i]))
        paths.append(src)
    ref = tmp_path / "ref"
    ref.write_bytes(b"gpu")
    out = tmp_path / "trial"
    pace.run(tmp_path, tmp_path, out, ref, "long25", 3, *paths, balanced=True)
    assert [call.kwargs["balanced"] for call in local.call_args_list] == [True] * 3
    with (out / "long-inputs.csv").open() as f:
        inputs = list(csv.DictReader(f))
    assert [r["balance"] for r in inputs] == ["natural"] + ["graph-supply-long-balance-v1"] * 3
    base = cost.window_budget.envelope.Measurement(
        "long25", "B", 16, 24, 48, 2400, 300, 330, 18, 2100
    )
    receipt = dict(measurements_sha256=inputs[0]["sha256"])
    cost.check_source(base, inputs, clock, receipt, balanced=True)
    with pytest.raises(ValueError, match="source"):
        cost.check_source(base, inputs, clock, receipt)
    inputs[-1]["balance"] = "natural"
    with pytest.raises(ValueError, match="source"):
        cost.check_source(base, inputs, clock, receipt, balanced=True)


@pytest.mark.parametrize(("stage", "first"), [("B", 49057200), ("C", 49879600)])
def test_balanced_training_and_later_replays_share_exactly_one_bound_input_identity(
    stage: str,
    first: int,
    study: Any,
) -> None:
    layout = study.Layout((49_057_200, 822_400, 120_400), 3670001)
    w = layout.at(first)
    baseline = study.curriculum.measure(w, recipe="C128M6")
    current = w.case(recipe="C128M6", balanced=True)
    assert current.stage == stage
    assert isinstance(current, study.variable_pool.BalancedTall)
    expected = study.bind_balance(current, baseline)
    assert expected["rare"] > 0
    assert (
        w.identity(current.series(), recipe="C128M6", balanced=True) == expected["balance_sha256"]
    )
    assert current.series() == w.case(recipe="C128M6").series()
    measured = study.curriculum.measure(w, recipe="C128M6", balanced=True)
    assert measured == baseline | dict(
        rare=expected["rare"], shape_sha256=expected["balance_sha256"]
    )
    assert w.identity(current.series(), recipe="C128M6") != measured["shape_sha256"]
    a = layout.at(0)
    assert a.case(recipe="C128M6", balanced=True) == a.case(recipe="C128M6")
    with pytest.raises(ValueError, match="balance"):
        w.case(recipe="C128M6", balanced=1)


def test_packed_b_prioritizes_wide_rare_slots_in_their_own_window(study: Any) -> None:
    pool = study.variable_pool
    layout = study.Layout((49_057_200, 822_400, 120_400), 3670001)

    def packed(first: int, *, measured: bool = True, balanced: bool = True) -> Any:
        case = layout.at(first).case(recipe="C128M6", measured=measured, balanced=balanced)
        return replace(case, pages=128)

    first = packed(49_057_200)
    second = packed(49_059_600)
    slot = next(
        i for i in range(first.count) if first.role(i)[2] == "other" and second.role(i)[2] == "rare"
    )
    wide = pool.variable.Group(6558, 96, (slot,))
    board = pool.speculative.Board(first)
    assert board.early(wide, second)
    assert not board.early(wide, first)
    assert not board.early(replace(wide, width=95), second)
    for control in (
        replace(second, pages=64),
        replace(second, pages=96),
        packed(49_059_600, measured=False),
        packed(49_059_600, balanced=False),
        packed(49_879_600),
    ):
        assert not pool.speculative.Board(control).early(wide)

    # Exercise actual page admission, retaining every group and page ID.
    series = study.relay.Series((first, second))
    farm = pool.Farm(first, -1, Mock(), series=series)
    expected: list[tuple[int, int]] = []
    ordinary: list[tuple[int, int]] = []
    for gid, group in enumerate(series.groups[:128]):
        farm._open(gid)
        for task in sorted(
            first.bundles(group),
            key=lambda g: pool.speculative.scheduling_weight(g, first.role),
            reverse=True,
        ):
            i = task.slots[0]
            if group.width >= 96 and first.role(i)[2] == "rare":
                expected.insert(0, (gid, i))
            else:
                ordinary.append((gid, i))
    assert expected
    assert [(t.gid, t.bundle.slots[0]) for t in farm.queue] == expected + ordinary
    assert not farm.board.open
    assert farm.pages == {i: i for i in range(128)}
