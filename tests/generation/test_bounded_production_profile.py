"""A bounded activation law is explicit; the original catalog remains unchanged."""

import copy
import json
import runpy
import sys
from pathlib import Path

import numpy as np
import pytest

from r0.modules import delivery as d
from r0.modules import generation as g
from r0.modules import priors as p


def test_original_profile_remains_default_and_new_profile_changes_only_eligible_controls() -> None:
    original = g.production_family_components()
    assert original == g.production_family_components(profile="original")
    bounded = g.production_family_components(profile="bounded-activations-v1")
    assert bounded.keys() == original.keys()
    for name in original:
        before = original[name]["mechanism"]
        after = copy.deepcopy(bounded[name]["mechanism"])
        if name == "graph/source-i2":
            assert before["construction"]["controls"]["request"]["geometry"]["version"] == (
                "geometry-graph-request-v1"
            )
            assert after["construction"]["controls"]["request"]["geometry"]["version"] == (
                "geometry-graph-bounded-activations-v1"
            )
            for component in ("proposals", "geometry"):
                after["construction"]["controls"]["request"][component]["limits"][
                    "working_bytes"
                ] = 8 * 1024**3
            after["construction"]["controls"]["request"]["geometry"]["version"] = (
                "geometry-graph-request-v1"
            )
        elif (
            name.startswith("graph/")
            and not name.startswith("graph/parents-")
            and name != "graph/pipeline"
        ):
            assert "version" not in before["construction"]["controls"]["source"]
            assert after["construction"]["controls"]["source"]["version"] == (
                "geometry-graph-bounded-activations-v1"
            )
            del after["construction"]["controls"]["source"]["version"]
        assert before == after
        assert bounded[name]["production_profile"] == "bounded-activations-v1"
    # Catalogs are independent mutable edit surfaces, never a global shared template.
    assert original == g.production_family_components()
    with pytest.raises(ValueError, match="profile"):
        g.production_family_components(profile="unknown")


@pytest.mark.parametrize("family", ["graph/lin", "graph/motif", "graph/source-i2"])
def test_bounded_profile_is_replayable_and_has_distinct_request_identity(
    family: str, tmp_path: Path
) -> None:
    requests: list[g.RunRequest] = []
    for profile in ("original", "bounded-activations-v1"):
        entry = g.production_family_components(profile=profile)[family]
        requests.append(
            g.dataset_family_request(
                task=p.LinearRecipe(),
                shape=p.TabICLShapeOptions(
                    min_features=2,
                    max_features=2,
                    max_seq_len=16,
                    min_train_size=0.5,
                    max_train_size=0.5,
                ),
                mechanism=entry["mechanism"],
                seed=173,
                count=1,
                causal_limits=p.CausalLimits(**entry["causal_limits"]),
            )
        )
    assert d.Manifest((d.TaskSpec(family, requests[0]),)).document() != (
        d.Manifest((d.TaskSpec(family, requests[1]),)).document()
    )
    first = g.generate_requested_task(requests[1], 0)
    second = g.generate_requested_task(requests[1], 0)
    assert first.training_eligible
    assert first.task.source_task_id == second.task.source_task_id
    assert first.task.recipe_json == second.task.recipe_json
    np.testing.assert_array_equal(first.task.inputs, second.task.inputs)
    np.testing.assert_array_equal(first.task.targets, second.task.targets)
    assert "geometry-graph-bounded-activations-v1" in first.task.recipe_json
    archive = tmp_path / "tasks.zip"
    g.save_group(archive, [(0, first.task)], max_bytes=32 * 1024**2)
    reopened = next(g.load_group(archive))
    assert reopened.recipe_json == first.task.recipe_json
    assert reopened.source_task_id == first.task.source_task_id
    np.testing.assert_array_equal(reopened.inputs, first.task.inputs)
    np.testing.assert_array_equal(reopened.targets, first.task.targets)
    p.recipe_from_dict(
        json.loads(first.task.recipe_json)["recipe"], limits=requests[1].causal_limits
    )
    downgraded = json.loads(
        first.task.recipe_json.replace(
            '"geometry-graph-bounded-activations-v1"', '"geometry-graph-request-v1"'
        )
    )
    with pytest.raises(ValueError, match="differ|mismatch|invalid|replay|version"):
        p.recipe_from_dict(downgraded["recipe"], limits=requests[1].causal_limits)


def test_configuration_records_explicit_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "run.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "configure_production_run",
            "--out",
            str(target),
            "--production-profile",
            "bounded-activations-v1",
            "--families",
            "graph/motif",
            "--rows",
            "8",
            "--features",
            "2",
            "--datasets",
            "1",
            "--device",
            "cpu",
        ],
    )
    runpy.run_path(
        str(Path(__file__).parents[2] / "scripts/configure_production_run.py"), run_name="__main__"
    )
    document = json.loads(target.read_text())
    assert document["production_profile"] == "bounded-activations-v1"
    assert document["production_profiles"] == {"graph/motif": "bounded-activations-v1"}
    assert "geometry-graph-bounded-activations-v1" in json.dumps(document["manifest"])


def test_bounded_i2_reserves_aggregate_runtime_headroom_without_changing_laws() -> None:
    original = g.production_family_components()["graph/source-i2"]
    entry = g.production_family_components(profile="bounded-activations-v1")["graph/source-i2"]
    assert original["causal_limits"]["working_bytes"] == 8 * 1024**3
    assert entry["causal_limits"]["working_bytes"] == 16 * 1024**3
    controls = entry["mechanism"]["construction"]["controls"]["request"]
    for component in ("proposals", "geometry"):
        assert controls[component]["limits"] == entry["causal_limits"]
        assert controls[component]["raw_limits"]["working_bytes"] == 2 * 1024**3
    # Retained task35 seed33,4096x64 requires the full metadata+runtime estimate,
    # not just the runtime's 2,383,482,980-byte intermediate admission estimate.
    assert original["causal_limits"]["working_bytes"] < 4 * (32_739_031 + 2_383_482_980)
    assert entry["causal_limits"]["working_bytes"] >= 4 * (32_739_031 + 2_383_482_980)


@pytest.mark.parametrize(
    ("stage", "rows", "low", "high"),
    [("A", 1024, 0.30, 0.90), ("B", 25_000, 0.79, 0.81), ("C", 60_000, 0.79, 0.81)],
)
def test_stage_configuration_draws_context_within_its_bounds(
    stage: str, rows: int, low: float, high: float, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "stage.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "configure_production_run",
            "--out",
            str(target),
            "--stage",
            stage,
            "--rows",
            str(rows),
            "--features",
            "2",
            "--datasets",
            "8",
            "--device",
            "cpu",
            "--learning-rate",
            "0.002",
            "--learning-rate-schedule",
            "warmup-cosine",
            "--warmup-updates",
            "2",
            "--final-fraction",
            "0.05",
        ],
    )
    runpy.run_path(
        str(Path(__file__).parents[2] / "scripts/configure_production_run.py"), run_name="__main__"
    )
    doc = json.loads(target.read_text())
    assert doc["training"]["learning_rate"] == 0.002
    assert doc["training"]["learning_rate_schedule"] == "warmup-cosine"
    assert doc["training"]["warmup_updates"] == 2
    assert doc["training"]["final_fraction"] == 0.05
    manifest = d.Manifest.from_document(doc["manifest"])
    counts: set[int] = set()
    for spec in manifest.tasks:
        task = g.generate_requested_task(spec.request, spec.request.start).task
        assert len(task.context_indices) + len(task.query_indices) == rows
        assert low <= len(task.context_indices) / rows <= high
        counts.add(len(task.context_indices))
    assert len(counts) > 1
