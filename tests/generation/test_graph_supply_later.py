"""Preserve original 50M window boundaries and quotas in later stage CPU checks."""

import csv
import sys
from importlib import import_module
from pathlib import Path
from typing import Any

import pytest


@pytest.fixture
def study(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("graph_supply_audit.later")


def test_costly_chain_respects_the_original_partition_and_includes_a_partial_tail(
    study: Any,
) -> None:
    trial = dict(tables=1200, groups=100, cells=12000, flops=12000)
    rows = [dict(trial, groups=g) for g in [50, 100, 150, 175, 100, 100, 200]]
    rows[-1]["tables"] = 400
    assert study.identify(rows, trial, "initial") == rows[:3]
    assert study.identify(rows, trial, "heavy") == rows[3:6]
    assert study.identify(rows, trial, "tail") == rows[-1:]
    with pytest.raises(ValueError, match="chain selection"):
        study.identify(rows, trial, "best")


@pytest.mark.parametrize(
    ("stage", "first", "count", "start_seed", "workers"),
    [("B", 49057200, 7200, 3671228, 16), ("C", 49879600, 3600, 3671571, 12)],
)
def test_preparing_three_windows_keeps_each_shape_seed_and_proposal_range(
    study: Any, stage: str, first: int, count: int, start_seed: int, workers: int
) -> None:
    layout = study.Layout((49_057_200, 822_400, 120_400), 3670001)
    records: list[dict[str, Any]] = []
    for i in range(3):
        w = layout.at(first + i * count // 3)
        records.append(study.curriculum.measure(w, recipe="C128M6"))
    cases = study.series(records, stage, 3)
    assert cases.total == count
    assert [c.workers for c in cases.cases] == [3, 3, 3]
    assert [c.seed for c in cases.cases] == list(range(start_seed, start_seed + 3))
    assert all(c.stage == stage and c.pages == 16 and c.recipe == "C" for c in cases.cases)
    assert all(r["workers"] == workers for r in records)
    for c in cases.cases:
        assert all(c.role(i)[0] != "equal" for i in range(c.count))
    with pytest.raises(ValueError, match="worker count"):
        study.series(records, stage, workers + 1)
    records[0]["shape_sha256"] = "f" * 64
    with pytest.raises(ValueError, match="shape"):
        study.series(records, stage, 3)


def test_short_stage_cannot_stand_in_for_long_windows(study: Any) -> None:
    with pytest.raises(ValueError, match="later stage"):
        study.series([], "A", 3)


def test_long_replay_binds_grants_and_reports_the_helper_count(
    study: Any,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from unittest.mock import Mock

    series = object()
    before = tmp_path / "reference.gz"
    monkeypatch.setattr(study, "selected", Mock(return_value=(series, [{"index": 1227}])))
    monkeypatch.setattr(study.graph, "install", Mock())
    helper = dict(spares=2, splits=5, extra_tasks=9)
    generate = Mock(return_value=helper)
    monkeypatch.setattr(study.soak, "supply", generate)
    old = object()
    reference = Mock(return_value=old)
    audit = Mock()
    monkeypatch.setattr(study.soak, "reference_series", reference)
    monkeypatch.setattr(study.soak, "audit", audit)
    compare = Mock(return_value={"matching_inputs": True})
    monkeypatch.setattr(study.soak, "compare", compare)
    root = tmp_path / "replay"
    study.run(tmp_path, tmp_path, tmp_path, "B", "initial", 3, root, spares=2, repeat=before)
    trace = root / "supply.jsonl.gz"
    generate.assert_called_once_with(series, trace, spares=2, original=before)
    reference.assert_called_once_with(series, before)
    audit.assert_any_call(old, before, root / "reference")
    audit.assert_called_with(series, trace, root)
    compare.assert_called_once_with(before, trace)
    with (root / "long-helpers.csv").open() as f:
        assert list(csv.DictReader(f)) == [{k: str(v) for k, v in helper.items()}]
    assert (root / "long-match.csv").is_file()
    compare.side_effect = ValueError("different source")
    with pytest.raises(ValueError, match="different source"):
        study.run(
            tmp_path,
            tmp_path,
            tmp_path,
            "B",
            "initial",
            3,
            tmp_path / "bad",
            spares=2,
            repeat=before,
        )
    assert not (tmp_path / "bad" / "long-match.csv").exists()


def test_long_audit_declares_page_count_and_real_staging_bytes(
    tmp_path: Path, study: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import Mock

    windows = study.Layout((49_057_200, 822_400, 120_400), 3670001)
    records = [study.curriculum.measure(windows.at(49_057_200), recipe="C128M6")]
    original = study.series(records, "B", 3)
    monkeypatch.setattr(study, "selected", Mock(return_value=(original, records)))
    monkeypatch.setattr(study.graph, "install", Mock())
    generate = Mock(return_value={})
    monkeypatch.setattr(study.soak, "supply", generate)
    monkeypatch.setattr(study.soak, "audit", Mock())
    dest = tmp_path / "large"
    study.run(tmp_path, tmp_path, tmp_path, "B", "initial", 3, dest, pages=128)
    actual = generate.call_args.args[0]
    assert actual.groups == original.groups
    assert actual.cases[0].pages == 128
    assert original.cases[0].pages == 16
    with (dest / "long-staging.csv").open() as f:
        (row,) = list(csv.DictReader(f))
    assert int(row["pages"]) == 128
    with study.variable_pool.backing(actual.cases[0], series=actual) as file:
        assert int(row["bytes"]) == file.seek(0, 2)
        assert 0 < int(row["bytes"]) <= 64 * (104 << 20)
    generate.reset_mock()
    with pytest.raises(ValueError, match="staging pages"):
        study.run(tmp_path, tmp_path, tmp_path, "B", "initial", 3, tmp_path / "bad", pages=129)
    generate.assert_not_called()
