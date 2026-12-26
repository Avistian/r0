"""An explicitly sealed 10% search may enrich existing slots without changing the prior."""

from copy import deepcopy
from importlib import import_module
from types import SimpleNamespace
from typing import Any

import pytest

pytestmark = pytest.mark.usefixtures("pretrain_scripts")


def setup_policy(directed: bool) -> tuple[dict[str, Any], dict[str, Any], Any]:
    adaptive = import_module("graph_supply.adaptive")
    pressure = import_module("graph_supply.pressure")
    plan = import_module("pretrain.plan")
    relay = import_module("graph_supply.relay")
    layout = plan.select(45_000_000)
    first = 10_810_000
    case = layout.case(layout.at(first))
    series = relay.Series((case,))
    packet = dict(
        arm="pretrain",
        policy="metered-45m-v1",
        cores=64,
        first=first,
        stage="A",
        tables=case.count,
        campaign=dict(total=45_000_000, version="pretrain-91-7-2-v1"),
    )
    models = [dict(trees=[0.1] * 16, threshold=0.01) for _ in range(3)]
    p = adaptive.policy(packet, models, first - 1_080_000, "a" * 64, "b" * 64)
    if directed:
        q = pressure.study(first - 1_080_000, "a" * 64, "c" * 64)
        q["cells"][1][pressure.cell(400, 20)] = 200
        p = pressure.augment(packet, p, q)
    return packet, p, series


@pytest.mark.parametrize("directed", [False, True])
def test_increment_preserves_every_original_nomination_and_role(directed: bool) -> None:
    draws = import_module("graph_supply.adaptive_draws")
    packet, original, seq = setup_policy(directed)
    old = deepcopy(original)
    before = tuple(seq.groups)
    prior = draws.attach(dict(packet, adaptive=original), seq).focus[0]
    assert len(prior.targets) == 3000
    assert prior.directed is None if not directed else len(prior.directed) == 600
    policy = draws.expand(packet, original, "d" * 64)
    assert policy["sha256"] != original["sha256"]
    assert original == old
    window = draws.attach(dict(packet, adaptive=policy), seq).focus[0]
    assert prior.targets < window.targets
    assert len(window.targets) == 4000
    assert window.directed == prior.directed
    assert window.targets - prior.targets == window.extra
    assert len(window.extra) == 1000
    assert policy["allocation"]["extra"] == "rare-capped"
    assert sum(seq.cases[0].role(i) == ("typed", 2, "rare") for i in window.extra) == 400
    uniform = draws.expand(packet, original, "d" * 64, extra="ordinary")
    other = draws.attach(dict(packet, adaptive=uniform), seq).focus[0]
    assert len(other.extra) == 1000
    assert other.extra != window.extra
    assert sum(seq.cases[0].role(i) == ("typed", 2, "rare") for i in other.extra) < 400
    assert other.targets - other.extra == prior.targets
    assert all(seq.cases[0].role(i)[0] != "equal" for i in window.targets)
    assert tuple(seq.groups) == before
    for g in before:
        if window.extra.intersection(g.slots):
            assert 160 <= g.rows <= 640
            assert 4 <= g.width <= 64
    assert draws.attach(dict(packet, adaptive=policy), seq).focus[0] == window
    assert draws.attach(dict(packet, adaptive=original), seq).focus[0] == prior


def test_resealed_unapproved_rate_or_evidence_is_refused() -> None:
    adaptive = import_module("graph_supply.adaptive")
    draws = import_module("graph_supply.adaptive_draws")
    packet, old, _ = setup_policy(True)
    p = draws.expand(packet, old, "d" * 64)
    assert adaptive.require(packet, p) == old["models"]
    assert p["allocation"]["per_200"] == 20
    with pytest.raises(ValueError, match="already assigned"):
        draws.expand(packet, p, "f" * 64)
    with pytest.raises(ValueError, match="allocation"):
        draws.expand(packet, old, "unverified")
    for field, altered in (
        ("per_200", 15),
        ("per_200", 30),
        ("per_200", 20.0),
        ("first", 9_730_000),
        ("evidence", "unverified"),
        ("version", "unrecognized"),
        ("extra", True),
        ("extra", "rare-first"),
    ):
        bad = deepcopy(p)
        bad["allocation"][field] = altered
        del bad["sha256"]
        bad["sha256"] = adaptive._digest(bad)
        with pytest.raises(ValueError, match="allocation"):
            adaptive.require(packet, bad)


def test_late_shortage_never_pulls_equal_or_oversized_tables() -> None:
    def role(slot: int) -> tuple[str, int, str | None]:
        return ("equal", 2, None) if slot == 18 else ("typed", 2, "rare")

    draws = import_module("graph_supply.adaptive_draws")
    case = SimpleNamespace(
        count=200,
        stage="C",
        seed=163,
        role=role,
    )
    groups = [
        SimpleNamespace(rows=501, width=8, slots=tuple(range(19))),
        SimpleNamespace(rows=60000, width=512, slots=tuple(range(19, 200))),
    ]
    extra = draws.supplement(case, groups, frozenset(range(15)))
    assert extra <= frozenset({15, 16, 17})
    assert len(extra) == 2
    assert draws.supplement(case, groups, frozenset(range(18))) == frozenset()
    assert draws.supplement(case, groups, frozenset(range(15)), extra="ordinary") == frozenset(
        {15, 16, 17}
    )
