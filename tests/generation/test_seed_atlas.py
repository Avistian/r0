"""Tiny seed-atlas runs through the same functions as the CLI; the N=50 atlas is a script run."""

import copy
import importlib.util
import json
from functools import cache
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from r0.modules.priors import generate_task

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/build_seed_atlas.py"
REPORT_KEYS = {"schema_version", "atlas_id", "git_head", "environment", "request", "records"}
SUMMARY_KEYS = {"schema_version", "atlas_id", "git_head", "request", "stats_order", "groups"}
GROUP_KEYS = {"task_type", "family", "n_requested", "n_succeeded", "n_failed", "metrics"}
LABELS = ("rows", "features", "class balance", "correlation", "target variance")


@cache
def atlas() -> ModuleType:
    spec = importlib.util.spec_from_file_location("build_seed_atlas", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def tiny(**changes: Any) -> Any:
    fields: dict[str, Any] = dict(
        atlas_id="seed-atlas-test",
        families=("linear", "polynomial"),
        task_types=("regression",),
        n=2,
    )
    return atlas().AtlasRequest(**{**fields, **changes})


def build(root: Path, request: Any = None, **options: Any) -> dict[str, Any]:
    return atlas().build(
        request or tiny(), out=root / "v1", summary_out=root / "summary.json", **options
    )


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, Any]]:
    root = tmp_path_factory.mktemp("atlas")
    return root, build(root)


def test_run_is_deterministic(built: tuple[Path, dict[str, Any]], tmp_path: Path):
    root, first = built
    second = build(tmp_path)
    assert (tmp_path / "summary.json").read_text() == (root / "summary.json").read_text()
    strip = [{k: v for k, v in r.items() if k != "seconds"} for r in second["report"]["records"]]
    assert strip == [
        {k: v for k, v in r.items() if k != "seconds"} for r in first["report"]["records"]
    ]


def test_successful_tasks_have_requested_shape(built: tuple[Path, dict[str, Any]]):
    records = built[1]["report"]["records"]
    assert [(r["family"], r["seed"], r["task_id"]) for r in records] == [
        ("linear", 100000, 0),
        ("linear", 100001, 1),
        ("polynomial", 100000, 0),
        ("polynomial", 100001, 1),
    ]
    for record in records:
        assert record["status"] == "ok"
        assert record["recipe"] is not None
        assert (record["metrics"]["rows"], record["metrics"]["features"]) == (128, 8)
        assert record["metrics"]["class_balance"] is None
        assert record["metrics"]["target_variance"] > 0


def test_classification_balance_covers_every_declared_class(tmp_path: Path):
    result = build(tmp_path, tiny(families=("linear",), task_types=("binary",)))
    for record in result["report"]["records"]:
        balance = record["metrics"]["class_balance"]
        assert len(balance) == 2
        assert sum(balance) == pytest.approx(1)
        assert record["metrics"]["majority_class_share"] == max(balance)
    assert len(result["summary"]["groups"][0]["mean_class_balance"]) == 2


def test_report_and_summary_schemas(built: tuple[Path, dict[str, Any]]):
    root, result = built
    report = json.loads((root / "v1/atlas.json").read_text())
    summary = json.loads((root / "summary.json").read_text())
    assert set(report) >= REPORT_KEYS
    assert set(summary) >= SUMMARY_KEYS
    assert summary["stats_order"] == ["mean", "std", "min", "q25", "q50", "q75", "max"]
    for group in summary["groups"]:
        assert set(group) >= GROUP_KEYS
        assert set(group["metrics"]) == set(atlas().atlas_report.METRICS)
        assert "records" not in group
    assert summary["request"]["controls"]["regression"]["rows"] == 128
    assert summary["request"]["device"] == "cpu"
    for text in (json.dumps(report), json.dumps(summary)):
        assert "NaN" not in text
        assert "Infinity" not in text
    assert result["summary_text"] == (root / "summary.json").read_text()
    assert len(result["summary_text"].encode()) < 20 * 1024


def test_html_shows_families_and_summary_labels(built: tuple[Path, dict[str, Any]]):
    page = (built[0] / "v1/atlas.html").read_text()
    for text in ("linear", "polynomial", "seed-atlas-test", "<svg", "Failures", *LABELS):
        assert text in page
    assert "<script" not in page
    assert "http" not in page


def test_missing_base_summary_is_reported_not_raised(built: tuple[Path, dict[str, Any]]):
    base, source = atlas().load_base("HEAD", None, "docs/verification/seed-atlas/missing.json")
    assert base is None
    diff = atlas().atlas_report.compare(base, source, built[1]["summary"])
    assert diff["status"] == "NO_BASE_SUMMARY"
    with pytest.raises(ValueError, match="unknown base ref"):
        atlas().load_base("no-such-ref-for-seed-atlas", None)


def test_base_summary_diff_reports_expected_deltas(
    built: tuple[Path, dict[str, Any]], tmp_path: Path
):
    summary = built[1]["summary"]
    base = copy.deepcopy(summary)
    stats = base["groups"][0]["metrics"]["target_variance"]
    stats[0] -= 0.25
    stats[1] += 0.5
    path = tmp_path / "base.json"
    path.write_text(json.dumps(base))
    diff = atlas().atlas_report.compare(*atlas().load_base(None, path), summary)
    assert diff["status"] == "COMPARED"
    assert not diff["request_changed"]
    first = diff["groups"][0]["metrics"]["target_variance"]
    assert first["mean"]["abs_change"] == pytest.approx(0.25, rel=1e-5)
    assert first["std"]["abs_change"] == pytest.approx(-0.5, rel=1e-5)
    assert first["mean"]["standard_error"] > 0
    second = diff["groups"][1]["metrics"]["target_variance"]
    assert second["mean"]["abs_change"] == 0


def test_generation_failures_are_recorded_not_retried():
    calls: list[tuple[int, int]] = []

    def flaky(recipe: Any, *, seed: int, task_id: int) -> Any:
        calls.append((seed, task_id))
        if seed == 100001:
            raise ValueError("injected generation failure")
        return generate_task(recipe, seed=seed, task_id=task_id)

    records = atlas().run_atlas(tiny(), generate=flaky)
    assert calls == [(100000, 0), (100001, 1)] * 2
    failed = [r for r in records if r["status"] != "ok"]
    assert [(r["family"], r["seed"]) for r in failed] == [
        ("linear", 100001),
        ("polynomial", 100001),
    ]
    for record in failed:
        assert record["status"] == "failed"
        assert record["stage"] == "generate_task"
        assert record["error"] == "ValueError: injected generation failure"
        assert record["metrics"] is None
        assert record["recipe"] is not None
    groups = atlas().summarize(tiny(), records, "0" * 40)["groups"]
    assert [(g["n_succeeded"], g["n_failed"]) for g in groups] == [(1, 1), (1, 1)]


def test_frozen_atlas_id_rejects_a_changed_request():
    with pytest.raises(ValueError, match="new atlas id"):
        atlas().run_atlas(atlas().AtlasRequest(n=2))
