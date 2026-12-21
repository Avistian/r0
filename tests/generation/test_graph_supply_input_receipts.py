"""An online campaign consumes actual prepared pages and an externally approved layout."""

import sys
from dataclasses import replace
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from test_graph_validation_gates import confidence, review


@pytest.fixture
def study(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    names = (
        "campaign",
        "on_track",
        "curriculum",
        "input_receipts",
        "input_replay",
        "paired_session",
        "pinned",
        "relay",
        "stability",
        "stage_checkpoint",
        "variable_pool",
        "variable_gpu",
    )
    m = SimpleNamespace(**{n: import_module("graph_supply." + n) for n in names})
    layout = m.curriculum.Layout((200, 49_999_600, 200), 1)
    w = layout.at(0)
    opts = dict(screened=True, balanced=True, measured=True, recipe="C128M6")
    case = replace(w.case(**opts), workers=1, pages=4)
    series = m.relay.Series((case,))
    receipt = dict(
        stage="A",
        index=0,
        first=0,
        tables=200,
        seed=1,
        shape_sha256=w.identity(series.groups, **opts),
    )
    m.layout, m.case, m.series, m.inventory = layout, case, series, [receipt]
    m.device = torch.device("cpu")

    def reviewed(path: Path, sha: str, scope: str) -> dict[str, Any]:
        assert m.on_track.file_digest(path) == sha
        return dict(sha256=sha, scores=review(m.on_track.review_rules, scope, 0.5))

    m.reviewer = reviewed
    probe = m.on_track.fixed_probe
    monkeypatch.setattr(probe, "assess", Mock(return_value=confidence(probe)))
    return m


def page(m: Any, gid: int, *, grant: bool = False) -> Any:
    group = m.series.groups[gid]
    slots = group.slots
    pool = m.variable_pool
    count, n, f = len(slots), group.rows, group.width
    ledger = m.campaign.Ledger(m.case.offset, 200, Mock())
    if grant:
        ledger.grant(slots[0], 1)
    records = tuple(
        dict(
            slot=s,
            classes=m.case.role(s)[1],
            location=0.0,
            scale=1.0,
            address=m.campaign.address(
                m.case.offset, 200, s, 16 * ledger.last_page(s), ledger.grant
            ),
        )
        for s in slots
    )
    dtype = np.int64 if records[0]["classes"] else np.float32
    context = pool.context_size(n)
    raw = pool.Batch(
        np.ones((count, n, f), np.float32),
        np.zeros((count, context), dtype),
        np.zeros((count, n - context), dtype),
        records,
    )
    return raw, dict(gid=gid, **ledger.receipt(slots))


@pytest.mark.parametrize(
    "error",
    [
        "wrong_slot",
        "wrong_class",
        "ungranted",
        "gap",
        "missing",
        "foreign",
        "wrong_last",
        "other_copy",
        "changed_input",
        "numpy_input",
        "self_signed",
    ],
)
def test_receipt_rejects_mismatches_before_training(study: Any, error: str) -> None:
    m = study
    raw, msg = page(m, 0, grant=True)
    first = raw.records[0]
    if error == "wrong_slot":
        first["slot"] += 1
    if error == "wrong_class":
        first["classes"] = 5 if first["classes"] != 5 else 4
    if error == "ungranted":
        first["address"] += 17
    if error == "gap":
        msg["issued"][0]["first"] += 17
    if error == "missing":
        msg.pop("issued")
    if error == "foreign":
        msg["grants"][0]["slot"] = 199
    if error == "self_signed":
        msg["expected_sha256"] = m.input_replay.digest(raw)
    source = m.pinned.Prepared(m.pinned.Copy(m.device), raw, msg)
    batch = source.batch
    if error == "other_copy":
        batch = replace(batch, values=batch.values.clone())
    if error == "changed_input":
        batch.values.fill_(2)
    if error == "numpy_input":
        batch.values.numpy().fill(2)
    progress = m.input_receipts.Receipts(m.series)
    with pytest.raises(ValueError, match="receipt|grant|address|boundary|prepared"):
        progress.accept(source, batch, last=error == "wrong_last")
    assert progress.position == 0


def test_full_declared_stage_can_advance_after_real_online_input_checks(
    study: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    m = study
    st = m.stability

    def windows(stage: str) -> dict[bool, Any]:
        return {
            k: st.learner.Window(
                st.make(stage, k, steps=6, profile="cpu", device=m.device), initial=0, target=64
            )
            for k in (True, False)
        }

    # Retain actual page checks, copy and optimizer. Use small slices for the network.
    objective = st.learner.Training.objective

    def miniature(trainer: Any, batch: Any, **kw: Any) -> Any:
        x = batch.values[:, :20, :2]
        return objective(trainer, type(batch)(x, batch.support[:, :14], batch.labels[:, :6]))

    monkeypatch.setattr(st.learner.Training, "objective", miniature)
    w = windows("A")
    plan = dict(stage="A", offset=m.case.offset, seed=1, version=m.input_replay.VERSION, steps=6)
    run = m.paired_session.Session(
        tmp_path,
        w,
        {k: plan for k in w},
        reviewer=m.reviewer,
        inventory=m.inventory,
        layout=m.layout,
    )
    pages_and_messages = [page(m, i, grant=i == 0) for i in range(len(m.series.groups))]
    pages = SimpleNamespace(read=Mock(side_effect=[x for x, _ in pages_and_messages]))
    pipe = SimpleNamespace(
        poll=Mock(return_value=True),
        recv=Mock(side_effect=[0.0, *(msg for _, msg in pages_and_messages)]),
        send=Mock(),
    )
    m.variable_gpu.consume(m.case, pages, pipe, m.device, w, series=m.series, session=run)
    assert run.cursor == 200
    restored = m.stage_checkpoint.replay_inputs(tmp_path, m.series, inventory=m.inventory)
    assert restored.order == tuple(range(len(pages_and_messages)))
    assert restored.grants == tuple(pages_and_messages[0][1]["grants"])
    scores = {"classification": 0.8, "regression": 0.8}
    good = st.Evidence(0.01, 0.31, 70.0, 0.01, True, 1.0, 2.0, True, scores, scores, 0.05)
    entry = m.stage_checkpoint.latest(tmp_path)[1]
    incoming = windows("B")

    def promote(layout: Any) -> None:
        m.stage_checkpoint.advance_pair(
            tmp_path,
            incoming,
            source_digest=entry["sha256"],
            evidence=good,
            layout=layout,
            inventory=m.inventory,
        )

    for wrong in (
        None,
        m.curriculum.Layout((400, 49_999_400, 200), 1),
        m.curriculum.Layout((200, 49_999_400, 400), 1),
    ):
        with pytest.raises(ValueError, match="allocation"):
            promote(wrong)
    with monkeypatch.context() as patch:
        patch.setattr(m.on_track, "VERSION", "changed-protocol")
        with pytest.raises(ValueError, match="review"):
            promote(m.layout)
    promote(m.layout)
    other = m.curriculum.Layout((200, 200, 49_999_600), 1)
    b = other.at(200)
    opts = dict(screened=True, balanced=True, measured=True, recipe="C128M6")
    case = b.case(**opts)
    mark = b.identity(case.series(), **opts)
    row = dict(stage="B", index=b.index, first=200, tables=200, seed=b.seed, shape_sha256=mark)
    next_plan = dict(plan, stage="B", seed=b.seed, offset=case.offset)
    with pytest.raises(ValueError, match="allocation"):
        m.paired_session.Session(
            tmp_path / "B",
            incoming,
            {k: next_plan for k in incoming},
            reviewer=m.reviewer,
            inventory=[row],
            layout=other,
        )
    for k in w:
        torch.testing.assert_close(
            incoming[k].trainer.net.state_dict(), w[k].trainer.net.state_dict(), rtol=0, atol=0
        )


@pytest.mark.parametrize("changed", ["bytes", "grants", "nothing"])
def test_replay_checks_independent_grants_and_bytes(study: Any, changed: str) -> None:
    m = study
    group = m.series.groups[0]
    raw, msg = page(m, 0, grant=True)
    tape: list[dict[str, Any]] = []
    for gid in range(len(m.series.groups)):
        data, info = page(m, gid, grant=gid == 0)
        tape.extend(info["issued"])
        tape.append(
            dict(
                section="update",
                gid=gid,
                slots=m.series.groups[gid].slots,
                input_sha256=m.input_replay.digest(data),
            )
        )
    if changed == "bytes":
        raw.values.fill(2)
    if changed == "grants":
        # A grant for an unrelated future slot still consumes campaign addresses.
        second = m.series.groups[1].slots[0]
        msg["issued"].append(
            dict(section="grant", slot=second, page=1, first=msg["issued"][0]["first"] + 17)
        )
    msg["expected_sha256"] = m.input_replay.digest(raw)
    source = m.pinned.Prepared(m.pinned.Copy(m.device), raw, msg)
    assert source.slots == group.slots
    progress = m.input_receipts.Receipts(m.series, m.series.replay(tape))
    if changed == "nothing":
        assert (
            progress.accept(source, source.batch, False)["input_sha256"] == msg["expected_sha256"]
        )
    else:
        with pytest.raises(ValueError, match="replay"):
            progress.accept(source, source.batch, False)
        assert not progress.position


def test_online_inventory_requires_layout_or_explicit_partial(study: Any, tmp_path: Path) -> None:
    m = study
    models = {
        k: m.stability.learner.Window(
            m.stability.make("A", k, steps=6, profile="cpu", device=m.device), initial=0, target=64
        )
        for k in (True, False)
    }
    plan = dict(stage="A", offset=m.case.offset, seed=1, version=m.input_replay.VERSION, steps=6)
    with pytest.raises(ValueError, match="allocation"):
        m.paired_session.Session(
            tmp_path,
            models,
            {k: plan for k in models},
            Mock(return_value={"holdout": 0.8}),
            panel="synthetic",
            inventory=m.inventory,
        )
    assert not list(tmp_path.iterdir())


def test_approved_replay_cannot_be_cleared_on_consumer_entry(study: Any, tmp_path: Path) -> None:
    m = study
    models = {
        k: m.stability.learner.Window(
            m.stability.make("A", k, steps=6, profile="cpu", device=m.device), initial=0, target=64
        )
        for k in (True, False)
    }
    plan = dict(stage="A", offset=m.case.offset, seed=1, version=m.input_replay.VERSION, steps=6)
    with pytest.raises(ValueError, match="reviewer"):
        m.paired_session.Session(
            tmp_path,
            models,
            {k: plan for k in models},
            Mock(return_value={"holdout": 0.8}),
            panel="synthetic",
            inventory=m.inventory,
            layout=m.layout,
        )
    assert not list(tmp_path.iterdir())
    session = m.paired_session.Session(
        tmp_path,
        models,
        {k: plan for k in models},
        reviewer=m.reviewer,
        inventory=m.inventory,
        layout=m.layout,
    )
    tape = m.series.replay(
        [
            dict(section="update", gid=i, slots=g.slots, input_sha256="a" * 64)
            for i, g in enumerate(m.series.groups)
        ]
    )
    session.verify_series(m.series, replay=tape)
    session.verify_series(m.series, replay=tape)
    with pytest.raises(ValueError, match="replay"):
        session.verify_series(m.series)
    assert session.receipts.replay is tape
