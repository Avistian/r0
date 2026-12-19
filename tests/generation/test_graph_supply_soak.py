"""Audit what reached the CPU sink without retaining whole table buffers."""

import gzip
import json
import sys
from dataclasses import replace
from importlib import import_module
from pathlib import Path
from typing import Any

import pytest


@pytest.fixture
def study(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("graph_supply_audit.soak")


def test_cpu_pool_size_does_not_change_the_planned_shapes(study: Any) -> None:
    layout = study.curriculum.Layout((49_057_200, 822_400, 120_400), 3670001)
    first = next(layout.chains(3))
    records: list[dict[str, Any]] = []
    for w in first:
        c = w.case(recipe="C128")
        records.append(
            dict(
                first=w.first, workers=c.workers, shape_sha256=w.identity(c.series(), recipe="C128")
            )
        )
    run = study.validate(records, 5, 96)
    assert run.total == 120000
    assert [c.workers for c in run.cases] == [5] * 3
    assert [c.pages for c in run.cases] == [96] * 3
    assert run.ends == [305, 624, 940]
    records[0]["shape_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="unmatched input plan"):
        study.validate(records, 5, 96)
    with pytest.raises(ValueError, match="resource envelope"):
        study.validate(records, 64, 96)


def test_wrong_delivery_fails_before_emitting_the_summary(study: Any, tmp_path: Path) -> None:
    case = replace(study.pool.cases("linked")[0], count=200, workers=2)
    series = study.relay.Series((case,))
    path = tmp_path / "events.gz"
    with gzip.open(path, "wt") as stream:
        for i, g in enumerate(series.groups):
            print(
                json.dumps(
                    dict(
                        section="update",
                        gid=i,
                        slots=g.slots,
                        addresses=[],
                        input_sha256="b" * 64,
                        elapsed=2 * i,
                    )
                ),
                file=stream,
            )
    with pytest.raises(ValueError, match="inventory"):
        study.audit(series, path, tmp_path)
    assert not (tmp_path / "cpu-supply.csv").exists()


def test_only_small_pages_may_use_a_96_batch_buffer(study: Any) -> None:
    original = study.pool.cases("linked")[0]
    assert original.pages == 64
    enlarged = replace(original, pages=96)
    with study.pool.backing(enlarged) as data, study.pool.Pages(enlarged, data.fileno()) as pages:
        assert len(pages.memory) == 1536 << 20
        values, _, _ = pages.views(95, 128, 64, 2, 2)
        values.fill(1)
        assert values.sum() == 128 * 64 * 2
    for invalid in (
        replace(enlarged, pages=97),
        replace(study.pool.configuration("long25"), pages=96),
        replace(study.pool.configuration("long60"), pages=96),
    ):
        with pytest.raises(ValueError, match="staging pages"), study.pool.backing(invalid):
            pytest.fail("unbounded staging")
