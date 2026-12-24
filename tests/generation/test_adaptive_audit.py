"""Credit scored exposures only after an optimizer step in the same specialist."""

from importlib import import_module
from types import SimpleNamespace
from typing import Any

import pytest

pytestmark = pytest.mark.usefixtures("pretrain_scripts")


def _case() -> Any:
    def index(gid: int) -> int:
        return 0

    adaptive_audit = import_module("graph_supply.adaptive_audit")
    adaptive_draws = import_module("graph_supply.adaptive_draws")

    models = [dict(trees=[0.1] * 16, threshold=0.05)] * 3
    return adaptive_audit.Census(
        SimpleNamespace(
            focus=(adaptive_draws.Window(models, frozenset((9, 10))),),
            focus_sha="c" * 64,
            index=index,
            groups=[SimpleNamespace(slots=(9,)), SimpleNamespace(slots=(10,))],
        )
    )


def _receipt(
    slot: int, *, gain: float = 0.6, status: str = "priority", rejected: int = 0
) -> dict[str, Any]:
    refused = status == "redraw"
    return dict(
        section="attempt",
        slot=slot,
        gid=slot - 9,
        address=100 * slot + rejected,
        attempt=rejected,
        classes=2,
        group="native",
        oob="accepted",
        status="refused" if refused else "accepted",
        reason="adaptive_redraw" if refused else None,
        categories=0,
        width=8,
        active=8,
        focus=dict(
            outcome=status, vector=[gain, 0, 0, 0, 1, 0.3, 0, 3, 7, 2, 0, 0, 0], redraws=rejected
        ),
    )


def _update(row: dict[str, Any], *, stepped: bool) -> dict[str, Any]:
    return dict(
        section="update",
        gid=row["gid"],
        slots=[row["slot"]],
        addresses=[row["address"]],
        classification=True,
        stepped=stepped,
    )


def test_optimizer_receipt_and_visible_exhaustion() -> None:
    tally = _case()
    one = _receipt(9)
    tally.observe(one)
    tally.observe(_update(one, stepped=False))
    assert tally.applied["priority"] == 0
    for i in range(2):
        tally.observe(_receipt(10, gain=0.0, status="redraw", rejected=i))
    two = _receipt(10, gain=0.0, status="limit", rejected=2)
    tally.observe(two)
    tally.observe(_update(two, stepped=True))
    report = tally.finish()
    assert report["nominated"] == 2
    assert report["redraws"] == 2
    assert report["priority"] == report["limit"] == 1
    assert report["by_task"]["binary"] == 1
    assert "priority_applied=1" in tally.line()


@pytest.mark.parametrize(
    "fault",
    [
        "wrong_gain",
        "malformed",
        "wrong_slot",
        "wrong_address",
        "skipped",
        "overcount",
        "early_limit",
        "missing",
        "ordinary",
    ],
)
def test_refuse_unbacked_priority_counts(fault: str) -> None:
    tally = _case()
    row = _receipt(9)
    update = _update(row, stepped=True)
    if fault == "wrong_gain":
        row["focus"]["vector"][0] = 0.0
    if fault == "malformed":
        row["focus"]["vector"] = [float("inf")] * 13
    if fault == "wrong_slot":
        row["slot"] = 11
    if fault == "wrong_address":
        update["addresses"] = [999]
    if fault == "early_limit":
        row.update(focus=dict(row["focus"], outcome="limit"))
    if fault == "missing":
        del row["focus"]
    if fault == "ordinary":
        row.update(status="refused", reason="unpredictable")

    def apply() -> None:
        tally.observe(row)
        tally.observe(update)
        if fault == "overcount":
            tally.observe(update)
        two = _receipt(10)
        tally.observe(two)
        if fault != "skipped":
            tally.observe(_update(two, stepped=True))
        tally.finish()

    with pytest.raises(ValueError, match="adaptive|curriculum"):
        apply()


def test_copy_to_journal_retains_priority_without_propagating_training_labels() -> None:
    import numpy as np
    import torch

    pinned = import_module("graph_supply.pinned")
    transport = import_module("graph_supply.transport")
    variable_worker = import_module("graph_supply.variable_worker")

    row = _receipt(9)
    samples = [SimpleNamespace(location=0.0, scale=1.0)]
    records = variable_worker.records([row], samples)
    cpu = transport.Batch(
        np.zeros((1, 128, 8), dtype="f"),
        np.zeros((1, 96), dtype="int64"),
        np.zeros((1, 32), dtype="int64"),
        tuple(records),
    )
    source = pinned.Prepared(pinned.Copy(torch.device("cpu")), cpu, dict(gid=0))
    census = _case()
    census.series.cases = [SimpleNamespace(seed=42, offset=123)]
    census.series.focus_sha = "c" * 64
    event = source.event(census.series)
    assert event["selection"] == ["c" * 64, [[9, "priority", 0]]]
    assert "labels" not in event
    census.observe(row)
    census.observe(_update(row, stepped=True))
    assert census.journal == {0: event["selection"]}
    census.observe(_receipt(10))
    census.observe(_update(_receipt(10), stepped=True))
    with pytest.raises(ValueError, match="checkpoint journal"):
        census.finish({0: event["selection"]})


def test_ordinary_receipt_has_no_new_fields() -> None:
    variable_worker = import_module("graph_supply.variable_worker")

    row = _receipt(9)
    del row["focus"]
    clean = variable_worker.records([row], [SimpleNamespace(location=0.0, scale=1.0)])
    assert set(clean[0]) == {"slot", "classes", "address", "location", "scale"}


def test_loss_nominations_require_complete_applied_receipts() -> None:
    audit = _case()
    window = audit.series.focus[0]
    audit.series.focus = (type(window)(window.models, window.targets, frozenset({9})),)
    measured = type(audit)(audit.series)
    first, second = _receipt(9), _receipt(10)
    measured.observe(first)
    measured.observe(dict(_update(first, stepped=False), table_loss=[0.6], loss=0.6))
    assert "loss_priority=0 " in measured.line()
    measured.observe(second)
    measured.observe(dict(_update(second, stepped=True), table_loss=[0.2], loss=0.2))
    assert "loss_priority=1 " in measured.line()
    result = measured.finish()
    assert result["priority"] == 2
    assert result["pressure"] == dict(nominated=1, priority=1, limit=0)


def test_wrong_table_loss_count_is_detected_before_credit() -> None:
    prior = _case()
    w = prior.series.focus[0]
    prior.series.focus = (type(w)(w.models, w.targets, frozenset({9})),)
    audit = type(prior)(prior.series)
    r = _receipt(9)
    audit.observe(r)
    with pytest.raises(ValueError, match="table loss"):
        audit.observe(dict(_update(r, stepped=True), table_loss=[0.1, 0.3], loss=0.2))


def _rare(slot: int) -> tuple[str, int, str]:
    return "typed", 2, "rare"


def test_extra_slots_only_count_after_the_step() -> None:
    base = _case()
    w = base.series.focus[0]
    base.series.focus = (type(w)(w.models, w.targets, None, frozenset({9})),)
    base.series.cases = (SimpleNamespace(count=200, role=_rare),)
    audit = type(base)(base.series)
    a, b = _receipt(9), _receipt(10)
    audit.observe(a)
    audit.observe(_update(a, stepped=False))
    assert "extra_priority=0 " in audit.line()
    assert "unused_slots=18 " in audit.line()
    audit.observe(b)
    audit.observe(_update(b, stepped=True))
    assert "extra_priority=1 " in audit.line()
    result = audit.finish()
    assert result["allocation"] == dict(
        allowance=20, nominated=1, rare=1, priority=1, limit=0, unused=18
    )
    assert result["nominated"] == result["priority"] == 2


def test_new_slots_must_be_disjoint_from_directed_draws() -> None:
    base = _case()
    w = base.series.focus[0]
    one = frozenset({9})
    base.series.focus = (type(w)(w.models, w.targets, one, one),)
    base.series.cases = (SimpleNamespace(count=200, role=_rare),)
    with pytest.raises(ValueError, match="extended"):
        type(base)(base.series)
