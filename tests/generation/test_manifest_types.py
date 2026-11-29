"""Resume manifests preserve numeric types while allowing ordinary JSON formatting."""

import json
from pathlib import Path
from typing import Any

import pytest

from r0.modules import generation as g
from r0.modules import priors as p


def plan() -> g.CoveragePlan:
    request = g.RunRequest(
        p.LinearRecipe(rows=16, context_rows=8, features=1, signal_features=1, active_features=1),
        seed=1,
        count=1,
        max_seconds=30,
        max_bytes=8_000_000,
        sampling=g.RecipeSampling("polynomial"),
    )
    return g.CoveragePlan((g.CoverageStratum("a", request),), total=1)


def forbidden(*args: Any, **kwargs: Any):
    raise AssertionError("worker must not start with changed manifest types")


@pytest.mark.parametrize("replacement", [True, 1.0])
@pytest.mark.parametrize("entry", ["inspect", "shard", "generate"])
def test_coverage_rejects_type_substitution_before_any_worker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    replacement: Any,
    entry: str,
) -> None:
    from r0.modules.generation.lib import coverage

    expected = plan()
    raw = json.loads(expected.to_json())
    raw["total"] = replacement
    (tmp_path / "coverage-plan.json").write_text(json.dumps(raw))
    monkeypatch.setattr(coverage, "run_guarded", forbidden)

    def invoke() -> None:
        if entry == "inspect":
            g.inspect_coverage(expected, tmp_path)
        elif entry == "shard":
            g.inspect_coverage_shard(expected, 0, tmp_path)
        else:
            g.run_coverage_shard(expected, 0, tmp_path)

    with pytest.raises(ValueError, match="different plan"):
        invoke()


@pytest.mark.parametrize("replacement", [True, 1.0])
@pytest.mark.parametrize("entry", ["inspect", "generate"])
def test_curriculum_rejects_nested_plan_type_substitution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    replacement: Any,
    entry: str,
) -> None:
    from r0.modules.generation.lib import curriculum_runs

    expected = g.CurriculumPlan((g.CurriculumPhase("first", plan()),))
    raw = json.loads(expected.to_json())
    raw["phases"][0]["plan"]["total"] = replacement
    (tmp_path / "curriculum-plan.json").write_text(json.dumps(raw))
    monkeypatch.setattr(curriculum_runs, "run_coverage_shard", forbidden)

    def invoke() -> None:
        if entry == "inspect":
            g.inspect_curriculum(expected, tmp_path)
        else:
            g.run_curriculum_shard(expected, 0, tmp_path)

    with pytest.raises(ValueError, match="different curriculum"):
        invoke()


def test_whitespace_and_object_key_order_are_not_identity_changes(tmp_path: Path) -> None:
    expected = plan()
    raw = json.loads(expected.to_json())
    reordered = dict(reversed(list(raw.items())))
    (tmp_path / "coverage-plan.json").write_text(json.dumps(reordered, indent=4))
    assert g.inspect_coverage(expected, tmp_path)["totals"]["pending"] == 1


def test_coverage_rejects_duplicate_keys_even_if_last_value_matches(tmp_path: Path) -> None:
    expected = plan()
    document = expected.to_json().replace('"total":1', '"total":true,"total":1')
    (tmp_path / "coverage-plan.json").write_text(document)
    with pytest.raises(ValueError, match="duplicate"):
        g.inspect_coverage(expected, tmp_path)


def test_terminal_seal_preserves_count_types(tmp_path: Path) -> None:
    expected = plan()
    assert g.run_coverage_shard(expected, 0, tmp_path).returncode == 0
    g.seal_coverage(expected, tmp_path)
    path = tmp_path / "coverage-seal.json"
    raw = json.loads(path.read_text())
    raw["report"]["totals"]["committed"] = True
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="contents changed"):
        g.seal_coverage(expected, tmp_path)
