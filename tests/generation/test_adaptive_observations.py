"""Join a real table loss to the original slot even in mixed-class and mixed-source updates."""

from importlib import import_module
from types import SimpleNamespace
from typing import Any

import pytest

pytestmark = pytest.mark.usefixtures("pretrain_scripts")


def example() -> tuple[Any, dict[str, Any]]:
    obs = import_module("pretrain.observations")
    slots = (9, 1, 5, 6, 8)
    group = SimpleNamespace(rows=180, width=8, slots=slots)
    types = {
        9: ("native", 2),
        1: ("history", 3),
        5: ("typed", 2),
        6: ("nine-wide", 2),
        8: ("equal", 2),
    }

    def role(slot: int) -> tuple[str, int, None]:
        return *types[slot], None

    case = SimpleNamespace(seed=3001, offset=40001, role=role)
    focus = SimpleNamespace(directed={9}, targets={1, 9})
    trial = obs.Window(case, [group], focus, "a" * 64)
    row = dict(
        gid=0,
        seed=case.seed,
        offset=case.offset,
        classification=True,
        slots=list(slots),
        addresses=[9011, 1002, 5005, 6006, 8008],
        count=5,
        selection=["a" * 64, [[9, "priority", 0], [1, "limit", 2]]],
        table_loss=[0.1, 2.8, 0.6, 0.5, 1.0],
        loss=1.0,
    )
    return trial, row


def test_measure_every_family_but_do_not_learn_from_previous_nominations() -> None:
    trial, row = example()
    trial.observe(row)
    summary = trial.finish()
    assert summary["tables"] == 5
    totals = {r["group"]: r for r in summary["cells"]}
    assert totals["typed"]["mode"] == "ordinary"
    assert totals["typed"]["loss"] == 0.6
    assert totals["history"]["classes"] == 3
    assert totals["history"]["mode"] == "base_limit"
    assert totals["native"]["mode"] == "directed_priority"
    assert totals["equal"]["family"] != "graph_scm"
    assert totals["nine-wide"]["height"] == 0
    assert totals["nine-wide"]["width"] == 0
    with pytest.raises(ValueError, match="update"):
        trial.observe(row)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("selection", ["a" * 64, [[9, "priority", 0]]]),
        ("selection", ["a" * 64, [[9, "priority", 0], [1, "priority", 2], [6, "limit", 2]]]),
        ("table_loss", [5.0]),
        ("table_loss", [0.0] * 5),
        ("offset", 0),
        ("classification", False),
        ("slots", [1, 9, 5, 6, 8]),
        ("table_loss", [float("nan")] * 5),
    ],
)
def test_bad_update_cannot_measure_a_slot(key: str, value: Any) -> None:
    trial, row = example()
    with pytest.raises(ValueError, match="update|loss|choice"):
        trial.observe({**row, key: value})


def test_per_class_adjustment_and_no_reward_for_already_selected_examples() -> None:
    obs = import_module("pretrain.observations")
    cells: list[dict[str, Any]] = []
    for group in ("typed", "native", "nine-wide", "history"):
        for classes in (2, 6):
            n = 52 if classes == 2 or group != "history" else 600
            loss = 0.22 if classes == 2 else 1.6
            if group == "native" and classes == 2:
                loss += 0.1
            r = dict(
                group=group,
                classes=classes,
                count=n,
                height=2,
                width=1,
                mode="ordinary",
                family="graph_scm",
                loss=loss * n,
            )
            cells.extend((r, dict(r, mode="base_priority", loss=1000.0 * n)))
    history = [dict(cells=cells) for _ in range(10)]
    result, _ = obs.excess(history)
    assert result[1][0] > 0
    assert result[2] == [0] * 4
    assert sum(map(sum, result)) == result[1][0]
    assert not any(map(any, obs.excess(history[:3])[0]))
