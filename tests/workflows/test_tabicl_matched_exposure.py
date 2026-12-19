"""Local verification for matched_exposure."""

import hashlib
import json
import sys
from importlib import import_module
from pathlib import Path
from types import ModuleType

import pytest


@pytest.fixture
def study(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    root = Path(__file__).parents[2]
    paths = [
        "docs/verification/issue367/tabicl",
        "scripts/mixture366",
        "scripts/mixture367",
        "scripts",
    ]
    monkeypatch.setattr(sys, "path", [*(str(root / p) for p in paths), *sys.path])
    return import_module("matched_exposure")


def test_repeat_inputs_must_match_the_registered_decision(
    study: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    record = dict(
        selected="search",
        original="a" * 64,
        index="b" * 64,
        primary="c" * 64,
        errors="d" * 64,
        selection="e" * 64,
        replay="f" * 64,
        seal="1" * 64,
    )
    encoded = json.dumps(record).encode()
    decision = tmp_path / "repeat-decision.json"
    decision.write_bytes(encoded)
    monkeypatch.setattr(
        study.typed_remote,
        "REPEAT_DECISION_SHA256",
        hashlib.sha256(encoded).hexdigest(),
        raising=False,
    )
    proof: dict[str, object] = dict(
        primary_sha256=record["primary"],
        errors_sha256=record["errors"],
        source_seal=record["seal"],
        replay_sha256=record["replay"],
        prior_index=record["original"],
        populations={"search-repeat": {"index_sha256": record["index"]}},
    )

    def check(info: dict[str, object], digest: str = record["selection"]) -> None:
        study.check_repeat(tmp_path, info, "search", digest)

    check(proof)
    for field in ("primary_sha256", "errors_sha256", "source_seal", "replay_sha256", "prior_index"):
        with pytest.raises(ValueError, match="decision"):
            check({**proof, field: "0" * 64})
    with pytest.raises(ValueError, match="decision"):
        check(proof, "0" * 64)
    decision.write_bytes(encoded + b"\n")
    with pytest.raises(ValueError, match="decision"):
        check(proof)


def test_history_and_divisor_counts_are_identical_to_the_typed_schedule(study: ModuleType) -> None:
    def slot(index: int, kind: str) -> dict[str, object]:
        return dict(slot=index, task_type=kind, window=0, identity="example")

    rows = [slot(3, "binary"), slot(4, "multiclass"), slot(5, "regression"), slot(6, "binary")]
    expected = study.signature(rows)
    counts = study.check(rows, expected, 2, 1)
    assert counts["1"] == {"cross_entropy": 2}
    assert counts["2"] == {"cross_entropy": 1, "pinball_per_quantile": 1}
    reordered = rows[::-1]
    with pytest.raises(ValueError, match="order"):
        study.check(reordered, expected, 2, 1)
    with pytest.raises(ValueError, match="order"):
        study.check([dict(rows[0], class_order=[1, 0]), *rows[1:]], expected, 2, 1)
    renamed = [dict(r, identity=f"new{i}") for i, r in enumerate(rows)]
    assert study.check(renamed, expected, 2, 1) == counts


def test_window_counts_must_reproduce_physical_coverage(study: ModuleType) -> None:
    counts = dict(
        tables=10,
        categories=60,
        typed=4,
        features=150,
        wide=3,
        binary=3,
        multiclass=4,
        regression=3,
        windows=40,
        query_targets=10240,
    )
    views = dict(
        tables=40,
        categorical_features=240,
        categorical_tables=16,
        features=600,
        wide_above_64=12,
        binary=12,
        multiclass=16,
        regression=12,
        context_rows=30720,
        queries=10240,
    )
    study.exposure(counts, views)
    for k in views:
        with pytest.raises(ValueError, match="exposure"):
            study.exposure(counts, {**views, k: views[k] + 1})


def test_repeat_windows_are_available_to_the_trajectory_reader(
    study: ModuleType, tmp_path: Path
) -> None:
    base = tmp_path / "repeat"
    base.mkdir()
    name = "paper-v2-search-repeat-a-windows.json"
    study.save_windows(tmp_path, base, name, dict(seed=36701))
    assert (tmp_path / name).read_bytes() == (base / name).read_bytes()
    with pytest.raises(FileExistsError):
        study.save_windows(tmp_path, base, name, dict(seed=36702))
    assert (tmp_path / name).read_bytes() == (base / name).read_bytes()
