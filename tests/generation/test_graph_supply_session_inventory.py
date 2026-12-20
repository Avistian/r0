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


def new(modules: Any, root: Path, first: Any, *, offline: bool = True, **kw: Any) -> Any:
    st = modules.stability
    models = {}
    plans = {}
    for k in (True, False):
        engine = st.make(first.stage, k, steps=10, profile="cpu", device=torch.device("cpu"))
        models[k] = st.learner.Window(engine, initial=0, target=64)
        plans[k] = dict(
            stage=first.stage, steps=10, version="test", offset=first.offset, seed=first.seed
        )
        if offline:
            plans[k]["receipt"] = "b" * 64
    return modules.paired_session.Session(
        root,
        models,
        plans,
        Mock(return_value={"holdout": 0.77}),
        panel="synthetic",
        diagnostic=offline and kw.get("inventory") is not None,
        partial=not offline and kw.get("inventory") is not None and "layout" not in kw,
        **kw,
    )


def test_calibrated_campaign_refuses_unbound_optimizer_before_loading_any_page(
    tmp_path: Path, modules: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    m = modules
    case = m.curriculum.Window(0, "A", 0, 200, 11).case(recipe="C128M6", screened=True)
    consume = Mock()
    monkeypatch.setattr(m.pinned, "consume", consume)
    with pytest.raises(ValueError, match="inventory"):
        new(m, tmp_path, case)
    assert not (tmp_path / "latest.json").exists()
    legacy = import_module("graph_supply.variable_pool").configuration("packed24")
    run = new(m, tmp_path, legacy)
    with pytest.raises(ValueError, match="inventory"):
        m.variable_gpu.consume(case, None, None, torch.device("cpu"), run.windows, session=run)
    consume.assert_not_called()
    run.plans[True]["offset"] = case.offset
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


def episode(index: int, count: int, classification: bool) -> Any:
    batch = import_module("graph_supply_audit.recovery").episode(index)[0]
    x = batch.values[:1].repeat(count, 1, 1)
    target = x[..., 0] + x[..., 1]
    if classification:
        target = (target > 0).long()
    return type(batch)(x, target[:, :14], target[:, 14:])


def downstream(s: Any) -> dict[bool, Any]:
    return {
        head: s.learner.Window(
            s.make("B", head, steps=4, profile="cpu", device=torch.device("cpu")),
            initial=0,
            target=64,
        )
        for head in (True, False)
    }


def passing(s: Any) -> Any:
    scores = {"classification": 0.55, "regression": 0.51}
    return s.Evidence(0.01, 0.31, 70.0, 0.01, True, 1.0, 2.0, True, scores, scores, 0.05)


@pytest.mark.parametrize(("batches", "steps"), [((32, 32, 64, 4), 3), ((32, 64, 32, 4), 2)])
def test_complete_campaign_depends_on_consumed_tables_even_when_update_count_changes(
    tmp_path: Path, modules: Any, batches: tuple[int, ...], steps: int
) -> None:
    checkpoint = import_module("graph_supply.stage_checkpoint")
    rows, cases = staged(modules)
    run = new(modules, tmp_path, cases[0], inventory=rows[:1])
    run.verify_series(modules.relay.Series(cases[:1]))
    for i, count in enumerate(batches):
        run.add(episode(i, count, True), last=i == len(batches) - 1)
    run.add(episode(9, 68, False), last=True)
    run.boundary(200, end=True)
    assert run.windows[True].step == steps
    assert run.windows[False].step == 1
    assert run.validate.call_count == 4
    for head, count in ((True, 132), (False, 68)):
        w = run.windows[head]
        assert w.tables == count
        optimizer = w.trainer.optimizer
        assert optimizer.param_groups[0]["lr"] == pytest.approx(0.1 * optimizer.peak)
    _, entry = checkpoint.latest(tmp_path)
    with pytest.raises(ValueError, match="campaign|inventory|diagnostic"):
        checkpoint.advance_pair(
            tmp_path,
            downstream(modules.stability),
            source_digest=entry["sha256"],
            evidence=passing(modules.stability),
        )
    restored = new(modules, tmp_path, cases[0], inventory=rows[:1], resume_run=True)
    assert restored.cursor == 200
    with pytest.raises(modules.stability.Stop, match="complete|inventory"):
        restored.add(episode(12, 2, True), last=True)


def test_partial_campaign_cannot_move_to_the_next_stage_when_both_step_counters_are_full(
    tmp_path: Path, modules: Any
) -> None:
    checkpoint = import_module("graph_supply.stage_checkpoint")
    rows, cases = staged(modules)
    run = new(modules, tmp_path, cases[0], inventory=rows)
    # Force ten short, flushed updates in each specialist before the 600-table plan is full.
    for i in range(10):
        run.add(episode(i, 13 if i < 9 else 15, True), last=True)
        run.add(episode(20 + i, 7 if i < 9 else 5, False), last=True)
    run.boundary(200, end=True)
    _, entry = checkpoint.latest(tmp_path)
    assert run.windows[True].step == run.windows[False].step == 10
    with pytest.raises(ValueError, match="specialist|inventory|unfinished"):
        checkpoint.advance_pair(
            tmp_path,
            downstream(modules.stability),
            source_digest=entry["sha256"],
            evidence=passing(modules.stability),
        )
    with pytest.raises(ValueError, match="specialist|inventory"):
        run.inventory.check_progress(400, run.windows)


def test_campaign_rejects_wrong_table_counts_and_inadequate_update_limit(
    tmp_path: Path, modules: Any
) -> None:
    rows, cases = staged(modules)
    inventory = import_module("graph_supply.session_inventory").Inventory(rows)
    assert inventory.max_steps(True, 64) == 9
    assert inventory.max_steps(False, 64) == 6
    more = [dict(rows[0], first=4000 + 200 * i, index=20 + i, seed=4488 + i) for i in range(4)]
    with pytest.raises(ValueError, match="optimizer limit"):
        new(modules, tmp_path / "short", cases[0], inventory=more)
    with pytest.raises(ValueError, match="inventory"):
        new(modules, tmp_path / "bad", cases[0], inventory=[dict(rows[0], classification=133)])
    run = new(modules, tmp_path / "ok", cases[0], inventory=rows[:1])
    with pytest.raises(modules.stability.Stop, match="inventory"):
        run.add(episode(5, 133, True), last=True)
    assert run.cursor == 0


def test_campaign_rejects_missing_input_receipts_before_backward(
    tmp_path: Path, modules: Any
) -> None:
    rows, cases = staged(modules)
    run = new(modules, tmp_path, cases[0], inventory=rows[:1], offline=False)
    run.verify_series(modules.relay.Series(cases[:1]))
    with pytest.raises(ValueError, match="receipt"):
        run.add(episode(5, 2, True), last=False)
    assert run.cursor == run.windows[True].pending == 0


def test_campaign_refuses_promotion_without_final_head_validation(
    tmp_path: Path, modules: Any
) -> None:
    checkpoint = import_module("graph_supply.stage_checkpoint")
    rows, cases = staged(modules)
    run = new(modules, tmp_path, cases[0], inventory=rows[:1])
    run.add(episode(0, 132, True), last=True)
    run.add(episode(1, 68, False), last=True)
    run.windows[False].trainer.validated_tables = 0
    run.boundary(200, end=True)
    _, entry = checkpoint.latest(tmp_path)
    with pytest.raises(ValueError, match="unvalidated"):
        checkpoint.advance_pair(
            tmp_path,
            downstream(modules.stability),
            source_digest=entry["sha256"],
            evidence=passing(modules.stability),
        )


def test_torn_unpublished_tail_does_not_break_the_next_checkpoint(
    tmp_path: Path, modules: Any
) -> None:
    import json

    rows, cases = staged(modules)
    new(modules, tmp_path, cases[0], inventory=rows[:1])
    path = tmp_path / "events.jsonl"
    original = path.read_bytes()
    with path.open("ab") as stream:
        stream.write(b'{"section": "update", "cursor": ')
    run = new(modules, tmp_path, cases[0], inventory=rows[:1], resume_run=True)
    assert path.read_bytes().startswith(original)
    log = [json.loads(line) for line in path.read_bytes().splitlines()]
    assert log[-1]["section"] == "restored"
    assert log[-1]["torn_bytes"] == 32
    run.add(episode(0, 132, True), last=True)
    run.add(episode(1, 68, False), last=True)
    run.boundary(200, end=True)
    recovered = new(modules, tmp_path, cases[0], inventory=rows[:1], resume_run=True)
    assert recovered.cursor == 200


def test_committed_inputs_can_rebuild_a_chain_after_rollback(
    tmp_path: Path, modules: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    import numpy as np

    # Exercise complete receipts and real optimizer updates, with a small network input.
    def objective(trainer: Any, batch: Any) -> Any:
        small = type(batch)(batch.values[:, :20, :2], batch.support[:, :14], batch.labels[:, :6])
        return original(trainer, small)

    model = modules.stability.learner.Training
    original = model.objective
    monkeypatch.setattr(model, "objective", objective)
    pool = import_module("graph_supply.variable_pool")
    copy = modules.pinned.Copy(torch.device("cpu"))
    hashes: dict[int, str] = {}
    checkpoint = import_module("graph_supply.stage_checkpoint")
    rows, cases = staged(modules)
    run = new(modules, tmp_path, cases[0], inventory=rows[:2], offline=False)
    series = modules.relay.Series(cases[:2])
    run.verify_series(series)
    order: list[int] = []
    grants: list[dict[str, Any]] = []

    def window(i: int, salt: int) -> None:
        case = cases[i]
        groups = case.series()
        base = 0 if i == 0 else series.ends[0]
        ranked = [1, 0, *range(2, len(groups))]
        flags = {gid: bool(case.role(groups[gid].slots[0])[1]) for gid in ranked}
        last = {v: k for k, v in flags.items()}
        active = modules.campaign.Ledger(case.offset, case.count, Mock())
        # Allocate pages in a different order than their groups finish.
        for group in groups[:2]:
            active.grant(group.slots[0], 1)
        for gid in ranked:
            slots = list(groups[gid].slots)
            group = groups[gid]
            size = len(slots)
            rng = np.random.default_rng(salt + gid)
            x = rng.standard_normal((size, group.rows, group.width), dtype=np.float32)
            labels = (x[:, :, 0] > 0).astype(np.int64) if flags[gid] else x[:, :, 0].copy()
            records = tuple(
                dict(
                    slot=s,
                    classes=case.role(s)[1],
                    location=0.0,
                    scale=1.0,
                    address=modules.campaign.address(
                        case.offset, case.count, s, active.last_page(s) * 16, active.grant
                    ),
                )
                for s in slots
            )
            n = pool.context_size(group.rows)
            raw = pool.Batch(x, labels[:, :n].copy(), labels[:, n:].copy(), records)
            message = dict(gid=gid + (base if not run.start else 0), **active.receipt(slots))
            source = modules.pinned.Prepared(copy, raw, message)
            run.add(source.batch, last=last[flags[gid]] == gid, source=source)
            if salt != 10:
                hashes[base + gid] = source.sha256
                order.append(base + gid)
        if salt != 10:
            for group in groups[:2]:
                grants.extend(dict(g, segment=i) for g in active.for_slots(group.slots))
        run.boundary(200 * (i + 1), end=True)

    window(0, 0)
    with pytest.raises(ValueError, match="uncommitted"):
        checkpoint.replay_inputs(tmp_path, series, inventory=rows[:2])
    window(1, 10)
    checkpoint.latest(tmp_path)[0].rename(tmp_path / "intact.pt")
    run = new(
        modules,
        tmp_path,
        cases[0],
        inventory=rows[:2],
        offline=False,
        resume_run=True,
        previous=True,
    )
    run.verify_series(modules.relay.Series(cases[1:2]))
    window(1, 1)
    # A failed future attempt is outside the checkpoint's prefix.
    with (tmp_path / "events.jsonl").open("ab") as stream:
        stream.write(b'{"section": "update", ')
    tape = checkpoint.replay_inputs(tmp_path, series, inventory=rows[:2])
    assert tape.order == tuple(order)
    assert tape.grants == tuple(grants)
    for gid in order:
        assert tape.expected(gid) == hashes[gid]
    single = checkpoint.replay_inputs(
        tmp_path, modules.relay.Series(cases[1:2]), inventory=rows[:2]
    )
    assert single.order == tape.windows[1].order
    assert single.grants == tape.windows[1].grants
    with pytest.raises(ValueError, match="inventory"):
        checkpoint.replay_inputs(tmp_path, series, inventory=rows)


def test_a_made_up_hash_cannot_authorize_an_optimizer_update(tmp_path: Path, modules: Any) -> None:
    rows, cases = staged(modules)
    run = new(modules, tmp_path, cases[0], inventory=rows, offline=False)
    run.verify_series(modules.relay.Series(cases))
    with pytest.raises(ValueError, match="receipt"):
        run.add(episode(5, 2, True), last=True, source={"input_sha256": "a" * 64})
    assert run.cursor == 0
    assert not run.windows[True].trainer.optimizer.state


def test_inventory_must_cover_the_allocated_stage_before_it_can_authorize_promotion(
    modules: Any,
) -> None:
    layout = modules.curriculum.Layout((40_200, 200, 49_959_600), 29)
    selected = list(next(layout.chains(3)))
    rows = [
        dict(
            index=w.index,
            stage=w.stage,
            first=w.first,
            tables=w.count,
            seed=w.seed,
            shape_sha256="b" * 64,
        )
        for w in selected
    ]
    cls = import_module("graph_supply.session_inventory").Inventory
    assert len(rows) == 2
    for invalid in [rows[:1], rows[-1:], [dict(rows[0], tables=200)]]:
        with pytest.raises(ValueError, match="allocation"):
            cls(invalid).require_stage(layout)
    cls(rows).require_stage(layout)
    with pytest.raises(ValueError, match="allocation"):
        cls(rows).require_stage(modules.curriculum.Layout(layout.counts, 30))
