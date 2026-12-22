"""Distinguish batch counts from categorical predictors and table cells."""

import sys
from importlib import import_module
from typing import Any

import pytest


@pytest.fixture
def mix(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["docs/verification/rehearsal/rising", *sys.path])
    return import_module("exposure_view")


def record(classes: int, n: int, f: int, k: int) -> dict[str, Any]:
    return dict(
        section="attempt", status="accepted", classes=classes, rows=n, width=f, categories=k
    )


def test_refusals_never_contribute_columns_or_cells(mix: Any) -> None:
    tally = mix.Census()
    records = [
        dict(section="attempt", status="refused"),
        record(0, 100, 10, 5),
        dict(section="extra-attempt", status="accepted"),
        record(2, 25000, 256, 1),
        record(4, 100, 8, 0),
        dict(section="update"),
    ]
    assert list(tally.observe("C", iter(records))) == records
    inventory = [dict(stage="C", tables=3, regression=1, binary=1, multiclass=1, categorical=2)]
    dims = [
        dict(
            stage="C", tables=3, features=274, cells=6401800, long_wide=1, over_4096=1, over_25000=0
        )
    ]
    summary = tally.read(inventory, dims)
    total = summary["all"]
    assert total["tables"] == 3
    assert total["categorical"] == 2
    assert total["features"] == 274
    assert total["categories"] == 6
    assert total["cat_cells"] == 25500
    assert total["cells"] == 6401800
    assert total["long_wide"] == 1
    assert total["long_wide_cells"] == 6400000
    assert summary["binary"]["over_4096"] == 1
    assert summary["regression"]["categories"] == 5
    assert summary["multiclass"]["categories"] == 0
    for changes in (dict(tables=4), dict(categorical=3), dict(regression=2), dict(stage="A")):
        with pytest.raises(ValueError, match="exposure"):
            tally.read([{**inventory[0], **changes}], dims)
    for changes in (dict(features=280), dict(cells=0), dict(over_25000=1)):
        with pytest.raises(ValueError, match="exposure"):
            tally.read(inventory, [{**dims[0], **changes}])


def test_invalid_generator_counts_do_not_reach_the_lesson(mix: Any) -> None:
    for row in (
        record(2, 100, 10, 11),
        record(0, 100, 10, -1),
        record(1, 100, 5, 0),
        record(2, 0, 1, 1),
    ):
        with pytest.raises(ValueError, match="exposure"):
            list(mix.Census().observe("A", [row]))
