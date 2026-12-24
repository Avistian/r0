"""Loss-aware nominations preserve the sealed order, family, balance and exposure cap."""

import copy
from importlib import import_module
from types import SimpleNamespace
from typing import Any

import pytest

pytestmark = pytest.mark.usefixtures("pretrain_scripts")


def request() -> dict[str, Any]:
    return dict(
        arm="pretrain",
        policy="metered-45m-v1",
        cores=64,
        first=8650000,
        stage="A",
        tables=1080000,
        campaign=dict(total=45000000, version="pretrain-91-7-2-v1"),
    )


def study() -> dict[str, Any]:
    pressure = import_module("graph_supply.pressure")
    evidence = pressure.study(7570000, "a" * 64, "c" * 64)
    evidence["cells"][1][pressure.cell(1500, 8)] = 255
    evidence["cells"][0][pressure.cell(200, 190)] = 255
    return evidence


def test_resealed_unbounded_or_stale_pressure_is_rejected() -> None:
    adaptive = import_module("graph_supply.adaptive")
    pressure = import_module("graph_supply.pressure")
    packet = request()
    models = [dict(trees=[0.1] * 16, threshold=0.01) for _ in range(3)]
    before = adaptive.policy(packet, models, 7570000, "a" * 64, "b" * 64)
    p = pressure.augment(packet, before, study())
    assert adaptive.require(packet, p) == models
    assert "pressure" not in before
    assert p["sha256"] != before["sha256"]
    for field, altered in (
        ("through", 6490000),
        ("checkpoint", "b" * 64),
        ("study", "unsealed"),
        ("version", "unmeasured"),
        ("families", [[255] * 4] * 4),
        ("cells", [[True] * 48] * 2),
        ("cells", [[256] * 48] * 2),
        ("cells", [[255] * 49] * 2),
        ("rows", [512]),
    ):
        bad = copy.deepcopy(p)
        bad["pressure"][field] = altered
        del bad["sha256"]
        bad["sha256"] = adaptive._digest(bad)
        with pytest.raises(ValueError, match="loss priorities"):
            adaptive.require(packet, bad)


def test_targets_large_and_wide_cells_without_moving_any_slots() -> None:
    pressure = import_module("graph_supply.pressure")
    relay = import_module("graph_supply.relay")
    layout = import_module("pretrain.plan").select(45_000_000)
    case = layout.case(layout.at(8_650_000))
    series = relay.Series((case,))
    order = tuple(series.groups)
    all_slots, directed = pressure.nominate(case, order, study())
    assert len(all_slots) == 3000
    assert 0 < len(directed) <= 600
    assert directed < all_slots
    assert all(case.role(s)[0] != "equal" for s in all_slots)
    assert (all_slots, directed) == pressure.nominate(case, order, study())
    assert series.groups == list(order)
    found: set[tuple[int, int]] = set()
    for g in order:
        for s in directed.intersection(g.slots):
            head = int(bool(case.role(s)[1]))
            found.add((head, pressure.cell(g.rows, g.width)))
    assert found == {(1, pressure.cell(1500, 8)), (0, pressure.cell(200, 190))}


def test_family_weight_only_moves_nominations_and_never_relaxes_gates() -> None:
    pressure = import_module("graph_supply.pressure")
    window = SimpleNamespace(seed=19, stage="A", count=4000)
    roles = ("history", "typed", "nine-wide", "native", "equal")

    def role(slot: int) -> tuple[str, int, None]:
        return roles[slot % 5], 2, None

    window.role = role
    batches = [
        SimpleNamespace(rows=180, width=8, slots=tuple(range(i, i + 80)))
        for i in range(0, 4000, 80)
    ]
    risk = pressure.study(7570000, "a" * 64, "c" * 64)
    risk["families"][1][pressure.GROUPS.index("history")] = 255
    all_slots, directed = pressure.nominate(window, batches, risk)
    assert len(directed) == 60
    assert len(all_slots) == 300
    assert all(window.role(s)[0] == "history" for s in directed)
    assert all(window.role(s)[0] != "equal" for s in all_slots)
    risk["families"][1][pressure.GROUPS.index("history")] = 0
    neutral, directed = pressure.nominate(window, batches, risk)
    assert len(neutral) == 300
    assert not directed


def test_oversized_cases_are_never_moved_to_meet_the_goal() -> None:
    pressure = import_module("graph_supply.pressure")
    risk = study()
    risk["cells"][1][pressure.cell(60000, 512)] = 255
    batch = SimpleNamespace(rows=60000, width=512, slots=tuple(range(1200)))

    def same(_slot: int) -> tuple[str, int, None]:
        return "typed", 2, None

    window = SimpleNamespace(seed=19, stage="C", count=1200, role=same)
    assert pressure.nominate(window, [batch], risk) == (frozenset(), frozenset())


def test_loss_variant_round_trips_the_same_assignment() -> None:
    adaptive = import_module("graph_supply.adaptive")
    draws = import_module("graph_supply.adaptive_draws")
    pressure = import_module("graph_supply.pressure")
    relay = import_module("graph_supply.relay")
    layout = import_module("pretrain.plan").select(45_000_000)
    case = layout.case(layout.at(8_650_000))
    series = relay.Series((case,))
    models = [dict(trees=[0.1] * 16, threshold=0.01) for _ in range(3)]
    p = dict(request(), tables=40000)
    spec = adaptive.policy(p, models, 7570000, "a" * 64, "b" * 64)
    ordinary = draws.attach(dict(p, adaptive=spec), relay.Series((case,)))
    assert ordinary.focus[0].directed is None
    modified = pressure.augment(p, spec, study())
    result = draws.attach(dict(p, adaptive=modified), series)
    wanted, directed = pressure.nominate(case, series.groups, study())
    assert result.focus[0].directed == directed
    assert result.focus[0].targets == wanted
    assert result.focus_sha == modified["sha256"]
    assert ordinary.groups == result.groups
