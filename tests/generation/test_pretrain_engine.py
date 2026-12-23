"""Run the same planned batches and specialist clocks on the operator and worker."""

import hashlib
from importlib import import_module
from typing import Any

import pytest
import torch


@pytest.fixture
def engine(pretrain_scripts: None) -> Any:
    return import_module("pretrain.engine")


def approved(engine: Any, patch: pytest.MonkeyPatch, total: int, stage: str) -> Any:
    layout = engine.plan.select(total)
    marks: dict[str, list[str]] = {k: [] for k in "ABC"}
    for w in layout.windows():
        groups = marks[w.stage]
        if w.stage == stage and (
            len(groups) < 2 or w.end == sum(layout.counts[: 1 + "ABC".index(stage)])
        ):
            groups.append(w.identity(layout.case(w).series(), **engine.plan.POLICY))
        else:
            groups.append("f" * 64)
    digests = tuple(hashlib.sha256("".join(v).encode()).hexdigest() for v in marks.values())
    patch.setitem(engine.locks.SHAPES, total, digests)
    return dict(total=total, version=engine.plan.VERSION, digests=marks)


@pytest.mark.parametrize(
    ("total", "stage"), [(40_000_000, "A"), (45_000_000, "B"), (50_000_000, "C")]
)
def test_chain_checks_live_and_final_windows(
    engine: Any, monkeypatch: pytest.MonkeyPatch, total: int, stage: str
) -> None:
    packet = approved(engine, monkeypatch, total, stage)
    job = engine.Campaign(packet)
    first = job.chain(stage, 0, 2)
    assert first.total == dict(A=50000, B=4800, C=2400)[stage]
    info = engine.session_inventory.Inventory(job.inventory(stage))
    info.require_stage(job.Layout())
    info.verify(0, first)
    last = job.inventory(stage)[-1]
    cur = info.count - last["tables"]
    final = job.chain(stage, cur, 1)
    info.verify(cur, final)
    assert final.total + cur == info.count
    with pytest.raises(ValueError, match="crosses"):
        job.chain(stage, cur, 2)
    with pytest.raises(ValueError, match="exact start"):
        job.chain(stage, cur + 1, 1)
    with pytest.raises(ValueError, match="invalid production"):
        job.chain(stage, cur, 1, 65)
    with pytest.raises(ValueError, match="stage"):
        job.create(stage, job.inventory("B" if stage == "A" else "A"), "cpu")
    packet["digests"][stage][0] = "0" * 64
    with pytest.raises(ValueError, match="stage"):
        engine.Campaign(packet)


def test_paper_pair_inherits_the_safe_clock(engine: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    packet = approved(engine, monkeypatch, 40_000_000, "A")
    job = engine.Campaign(packet)
    rows = job.inventory("A")
    inv = engine.session_inventory.Inventory(rows)
    plans, windows = job.create("A", rows, torch.device("cpu"))
    for head, window in windows.items():
        assert plans[head]["steps"] == inv.goal(head)
        assert window.target == 64
        assert window.ends == inv.endpoints(head)
        assert window.trainer.optimizer.identity == job.OPTIMIZER
        assert window.trainer.net.config.profile == "paper"
        gates = [m for m in window.trainer.net.modules() if hasattr(m, "fp32")]
        assert len(gates) == 15
        assert all(m.fp32 and m.recompute for m in gates)
        assert window.trainer.optimizer.early_regression is (not head)
        assert not window.step_due(12, False)
        assert window.step_due(64, False)
    assert (
        56_000_000
        < sum(p.numel() for w in windows.values() for p in w.trainer.net.parameters())
        < 56_200_000
    )
    bound = {
        k: dict(
            inv.bind(p),
            validation_panel=engine.deferred.VERSION,
            allocation=engine.session_inventory.allocation_key(job.Layout()),
        )
        for k, p in plans.items()
    }
    heads = {
        name: dict(step=1, tables=inv.endpoints(head)[0], health={name: dict(count=1)})
        for head, name in engine.on_track.HEADS.items()
    }
    saved = dict(
        identity=engine.stage_checkpoint._pair_identity(windows, bound),
        journal=dict(prepared_tables=10000),
        cursor=10000,
        step=2,
        heads=heads,
    )
    job.check_resume("A", saved)
    saved["identity"]["classification"]["plan"]["version"] = "foreign"
    with pytest.raises(ValueError, match="identity"):
        job.check_resume("A", saved)
    with pytest.raises(ValueError, match="shorter|inventory|stage"):
        engine.Campaign(dict(packet, total=50_000_000))
    with pytest.raises(ValueError, match="selection"):
        engine.Campaign(dict(packet, version="old"))


def test_main_worker_selects_only_the_bound_profile_and_counts(
    engine: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    worker = import_module("rehearsal.worker")
    selected = approved(engine, monkeypatch, 45_000_000, "C")
    packet = dict(
        arm="pretrain", campaign=selected, stage="C", cursor=0, cores=64, windows=1, tables=1200
    )
    recipe = worker.recipe_for(packet)
    series = worker.series_for(packet)
    assert recipe.PROFILE == "paper"
    assert recipe.BOUNDED
    assert series.total == 1200
    assert series.cases[0].workers == 60
    assert "processed_tables=44101200/45000000" in worker.runtime.progress("C", 1200, 1200, recipe)
    with pytest.raises(ValueError, match="campaign"):
        worker.recipe_for(dict(packet, arm="control"))
    with pytest.raises(ValueError, match="segment"):
        worker.series_for(dict(packet, tables=1199))
    with pytest.raises(ValueError, match="approval"):
        worker.runtime.predecessors(None, "A", 10000, ["a" * 64], approvals={}, recipe=recipe)
