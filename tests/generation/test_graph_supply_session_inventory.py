"""An optimizer cursor can resume only on the next planned source window."""

import sys
from dataclasses import replace
from importlib import import_module
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest
import torch


@pytest.fixture
def modules(monkeypatch: pytest.MonkeyPatch) -> Any:
    from types import SimpleNamespace

    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    names = (
        "campaign",
        "curriculum",
        "paired_session",
        "pinned",
        "relay",
        "stability",
        "variable_gpu",
    )
    return SimpleNamespace(**{n: import_module("graph_supply." + n) for n in names})


def new(modules: Any, root: Path, first: Any, **kw: Any) -> Any:
    st = modules.stability
    models = {}
    plans = {}
    for k in (True, False):
        engine = st.make(first.stage, k, steps=10, profile="cpu", device=torch.device("cpu"))
        models[k] = st.learner.Window(engine, initial=0, target=64)
        plans[k] = dict(
            stage=first.stage, steps=10, version="test", offset=first.offset, seed=first.seed
        )
    return modules.paired_session.Session(
        root, models, plans, Mock(return_value={"holdout": 0.77}), panel="synthetic", **kw
    )


def test_calibrated_campaign_refuses_unbound_optimizer_before_loading_any_page(
    tmp_path: Path, modules: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    m = modules
    case = m.curriculum.Window(0, "A", 0, 200, 11).case(recipe="C128M6", screened=True)
    consume = Mock()
    monkeypatch.setattr(m.pinned, "consume", consume)
    run = new(m, tmp_path, case)
    with pytest.raises(ValueError, match="inventory"):
        m.variable_gpu.consume(case, None, None, torch.device("cpu"), run.windows, session=run)
    consume.assert_not_called()
    legacy = import_module("graph_supply.variable_pool").configuration("packed24")
    with pytest.raises(ValueError, match="inventory"):
        m.variable_gpu.consume(legacy, None, None, torch.device("cpu"), run.windows, session=run)
    consume.assert_not_called()


def staged(m: Any, stage: str = "A") -> Any:
    windows = [m.curriculum.Window(20 + i, stage, 4000 + 200 * i, 200, 4488 + i) for i in range(3)]
    opts = dict(recipe="C128M6", screened=True, measured=True, balanced=True)
    records: list[dict[str, Any]] = []
    cases: list[Any] = []
    for w in windows:
        c = w.case(**opts)
        records.append(
            dict(
                index=w.index,
                stage=stage,
                first=w.first,
                tables=w.count,
                seed=w.seed,
                shape_sha256=w.identity(c.series(), **opts),
            )
        )
        cases.append(replace(c, workers=2, pages=8))
    return records, cases


@pytest.mark.parametrize("stage", list("ABC"))
def test_cursor_is_stage_local_and_only_resources_can_change(modules: Any, stage: str) -> None:
    m = modules
    rows, cases = staged(m, stage)
    inventory = import_module("graph_supply.session_inventory").Inventory(rows)
    series = m.relay.Series
    inventory.verify(0, series(cases))
    inventory.verify(200, series(cases[1:]))
    inventory.verify(400, series(cases[-1:]))
    pool = import_module("graph_supply.variable_pool")
    cap = 61 if stage == "A" else 60
    inventory.verify(0, series([replace(cases[0], workers=cap)]))
    for bad_allocation in (0, True, cap + 1, 65):
        broken = replace(cases[0], workers=bad_allocation)
        with pytest.raises(ValueError, match="CPU allocation"):
            inventory.verify(0, series([broken]))
        with pytest.raises(ValueError, match="CPU allocation"):
            pool.Farm(broken, -1, Mock())
    with pytest.raises(ValueError, match="staging pages"):
        inventory.verify(0, series([replace(cases[0], pages=1024)]))
    for consumed, bad in (
        (0, cases[1:]),
        (200, cases),
        (400, cases[1:]),
        (600, cases),
        (11, cases),
    ):
        with pytest.raises(ValueError, match="inventory"):
            inventory.verify(consumed, series(bad))
    with pytest.raises(ValueError, match="inventory"):
        inventory.verify(0, series([replace(cases[0], seed=9)]))
    swapped = series(cases)
    swapped.groups[0], swapped.groups[1] = swapped.groups[1], swapped.groups[0]
    with pytest.raises(ValueError, match="inventory"):
        inventory.verify(0, swapped)
    no_policy = m.curriculum.Window(20, stage, 4000, 200, 4488).case(recipe="C128M6", measured=True)
    with pytest.raises(ValueError, match="inventory"):
        inventory.verify(0, series([no_policy]))
    # A caller cannot mutate the session by changing the original JSON records.
    rows[0]["shape_sha256"] = "0" * 64
    inventory.verify(0, series(cases[:1]))


def test_recovery_checks_all_later_hashes_and_rejects_a_skipped_window_before_copy(
    tmp_path: Path, modules: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows, cases = staged(modules)
    first = cases[0]
    new(modules, tmp_path, first, inventory=rows)
    changed = [*rows[:-1], dict(rows[-1], shape_sha256="b" * 64)]
    with pytest.raises(ValueError, match="incompatible|identity"):
        new(modules, tmp_path, first, inventory=changed, resume_run=True)
    run = new(modules, tmp_path, first, inventory=rows, resume_run=True)
    consume = Mock()
    monkeypatch.setattr(modules.pinned, "consume", consume)
    with pytest.raises(ValueError, match="inventory"):
        modules.variable_gpu.consume(
            cases[1], None, None, torch.device("cpu"), run.windows, session=run
        )
    consume.assert_not_called()
    modules.variable_gpu.consume(first, None, None, torch.device("cpu"), run.windows, session=run)
    consume.assert_called_once()


def test_windows_are_complete_ordered_and_bound_to_the_stage(tmp_path: Path, modules: Any) -> None:
    cls = import_module("graph_supply.session_inventory").Inventory
    rows, cases = staged(modules)
    for k, v in (
        ("stage", "B"),
        ("first", 4201),
        ("seed", 2),
        ("tables", 23),
        ("index", 8),
        ("shape_sha256", "x"),
    ):
        edited = [rows[0], dict(rows[1], **{k: v}), rows[2]]
        with pytest.raises(ValueError, match="inventory"):
            cls(edited)
    damaged: list[list[dict[str, Any]]] = [[], rows[1:] + rows[:1], rows[::2], [{}]]
    for invalid in damaged:
        with pytest.raises(ValueError, match="inventory"):
            cls(invalid)
    with pytest.raises(ValueError, match="inventory"):
        new(modules, tmp_path, cases[1], inventory=rows)
    proof = cls(rows)
    with pytest.raises(ValueError, match="inventory"):
        proof.bind(
            dict(stage="A", offset=cases[0].offset, seed=cases[0].seed, inventory_sha256="wrong")
        )
