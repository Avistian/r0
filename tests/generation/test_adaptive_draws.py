"""Only nominated slots can change. Every accepted table still belongs to the sealed inventory."""

from importlib import import_module
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

pytestmark = pytest.mark.usefixtures("pretrain_scripts")


def _gain(example: Any, row: dict[str, Any]) -> tuple[float, ...]:
    return (row["gain"], *([0] * 12))


def _native(slot: int) -> tuple[str, int, None]:
    return "native", 0, None


def _typed(slot: int) -> tuple[str, int, str]:
    return "typed", 2, "rare"


def _predicate(x: float) -> list[dict[str, Any]]:
    return [dict(trees=[0.1] * 16, threshold=x) for _ in range(3)]


def _candidate(slot: int, address: int, gain: float, classes: int = 0) -> dict[str, Any]:
    return dict(
        slot=slot,
        address=address,
        gain=gain,
        classes=classes,
        group="native",
        status="accepted",
        rows=256,
        width=8,
        oob="accepted",
    )


def test_nomination_is_fixed_before_observation() -> None:
    adaptive_draws = import_module("graph_supply.adaptive_draws")
    relay = import_module("graph_supply.relay")
    plan = import_module("pretrain.plan")

    layout = plan.select(45_000_000)
    case = layout.case(layout.at(7_570_000))
    series = relay.Series((case,))
    groups = tuple(series.groups)
    wanted = adaptive_draws.slots(series)[0]
    assert len(wanted) == 3000
    assert wanted == adaptive_draws.slots(series)[0]
    assert all(case.role(s)[0] != "equal" for s in wanted)
    assert all(
        160 <= g.rows <= 640 and 4 <= g.width <= 64 for g in groups if wanted.intersection(g.slots)
    )
    assert tuple(series.groups) == groups


@pytest.mark.parametrize(
    ("scores", "outcomes"),
    [
        ([0.07], ["priority"]),
        ([0.01, 0.02, 0.8], ["redraw", "redraw", "priority"]),
        ([0.01, 0.02, 0.01], ["redraw", "redraw", "limit"]),
    ],
)
def test_adaptive_admission_precedes_uniqueness_and_falls_back_explicitly(
    monkeypatch: pytest.MonkeyPatch, scores: list[float], outcomes: list[str]
) -> None:
    adaptive = import_module("graph_supply.adaptive")
    adaptive_draws = import_module("graph_supply.adaptive_draws")
    reuse = import_module("graph_supply.reuse")
    variable = import_module("graph_supply.variable")

    calls: list[Any] = []
    seen: list[tuple[int, str]] = []
    attempts: list[dict[str, Any]] = []

    def make(self: Any, job: Any, *, width: int) -> tuple[SimpleNamespace | None, dict[str, Any]]:
        calls.append(job)
        x = np.full((256, width), len(calls), dtype="f")
        return SimpleNamespace(values=x), _candidate(job.slot, job.address, scores[len(calls) - 1])

    monkeypatch.setattr(reuse.Producer, "__call__", make)
    monkeypatch.setattr(adaptive, "describe", _gain)

    def claim(slot: int, key: str) -> bool:
        seen.append((slot, key))
        return True

    group = variable.Group(256, 8, (11,))
    accepted = variable.make(
        group,
        count=200,
        offset=0,
        emit=attempts.append,
        role=_native,
        focus=adaptive_draws.Window(_predicate(0.01), frozenset((11,))),
        claim=claim,
    )
    assert len(seen) == len(accepted) == 1
    assert {r.slot for r in calls} == {11}
    assert [r["focus"]["outcome"] for r in attempts] == outcomes
    assert len({r.address for r in calls}) == len(calls) == len(scores)
    assert all(r["reason"] == "adaptive_redraw" for r in attempts[:-1])
    assert [r["status"] for r in attempts] == ["refused"] * (len(scores) - 1) + ["accepted"]


def test_rejections_do_not_spend_quota_and_duplicate_still_redraws(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adaptive = import_module("graph_supply.adaptive")
    adaptive_draws = import_module("graph_supply.adaptive_draws")
    reuse = import_module("graph_supply.reuse")
    variable = import_module("graph_supply.variable")

    calls: list[Any] = []
    claims: list[str] = []
    attempts: list[dict[str, Any]] = []

    def make(self: Any, job: Any, *, width: int) -> tuple[SimpleNamespace | None, dict[str, Any]]:
        calls.append(job)
        row = _candidate(job.slot, job.address, 0.01 if len(calls) in (2, 4) else 0.8)
        if len(calls) in (1, 3):
            return None, dict(row, status="refused", reason="unpredictable")
        return SimpleNamespace(values=np.full((256, width), len(calls), dtype="f")), row

    def claim(slot: int, key: str) -> bool:
        claims.append(key)
        return len(claims) > 1

    monkeypatch.setattr(reuse.Producer, "__call__", make)
    monkeypatch.setattr(adaptive, "describe", _gain)
    accepted = variable.make(
        variable.Group(256, 8, (11,)),
        count=200,
        offset=0,
        emit=attempts.append,
        claim=claim,
        role=_native,
        focus=adaptive_draws.Window(_predicate(0.01), {11}),
    )
    assert len(accepted) == 1
    assert len(claims) == 2
    assert [r.get("reason") for r in attempts] == [
        "unpredictable",
        "adaptive_redraw",
        "unpredictable",
        "adaptive_redraw",
        "duplicate_feature_matrix",
        None,
    ]


def test_only_nominated_draws_change_and_no_spill_to_next_typed_slot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adaptive = import_module("graph_supply.adaptive")
    adaptive_draws = import_module("graph_supply.adaptive_draws")
    plan = import_module("graph_supply.plan")
    reuse = import_module("graph_supply.reuse")
    variable = import_module("graph_supply.variable")

    selected: list[int] = []
    jobs: list[Any] = []
    emitted: list[dict[str, Any]] = []

    def make(self: Any, job: Any, *, width: int) -> tuple[SimpleNamespace | None, dict[str, Any]]:
        jobs.append(job)
        x = np.ones((256, width), dtype="f")
        row = dict(_candidate(job.slot, job.address, 0.4, 2), group="typed", balance="rare")
        return SimpleNamespace(values=x), row

    def describe(ex: Any, row: dict[str, Any]) -> tuple[float, ...]:
        selected.append(row["slot"])
        return (0.4, *([0] * 8), 2, 1, 0, 0)

    monkeypatch.setattr(reuse.Producer, "__call__", make)
    monkeypatch.setattr(adaptive, "describe", describe)
    variable.make(
        variable.Group(256, 8, (11, 12, 13)),
        count=200,
        offset=0,
        emit=emitted.append,
        role=_typed,
        focus=adaptive_draws.Window(_predicate(0.01), frozenset((12,))),
    )
    assert selected == [12]
    assert "focus" not in emitted[0]
    assert "focus" not in emitted[2]
    assert isinstance(jobs[1], plan.Sibling)
    assert not isinstance(jobs[2], plan.Sibling)
