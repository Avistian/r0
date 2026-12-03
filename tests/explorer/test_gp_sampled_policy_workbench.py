"""GP policy comparisons use the existing public sampler, archives and session."""

import base64
import io
import json
import zipfile
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.explorer import ExplorerSession


def _source(session: ExplorerSession, family: str, lifecycle: str = "plain") -> Any:
    catalog = session.request("construction_examples", {})["examples"]
    controls = next(
        value
        for name, value in catalog.items()
        if name.startswith(f"GP root DAG: {family} linear / regression")
    )
    source = g.GraphConstruction(json.dumps(controls), 17).build(
        p.CausalLimits(), episode_seed=31, task_id=37
    )
    assert isinstance(source, p.GPRootDAGRecipe)
    if lifecycle != "plain":
        source = p.calibrate_gp_root_dag(
            source, calibration_rows=32, calibration_seed=61, calibration_task_id=67
        )
        if lifecycle == "query":
            source = p.realize_gp_root_calibration_query(source, seed=71, task_id=73)
    return source


def _open_source(session: ExplorerSession, source: Any) -> p.TrainingTask:
    original = source if isinstance(source, p.GPRootDAGRecipe) else source.original
    task = p.generate_task(source, seed=original.source.seed, task_id=original.source.task_id)
    archive = session.output_dir / "original.zip"
    g.save_group(archive, [(original.source.task_id, task)], max_bytes=8 * 1024**2)
    session.request("open", {"archive": "original.zip", "task_id": original.source.task_id})
    return task


def _draft(family: str, bounds: str, *, kind: str = "hard") -> dict[str, Any]:
    draft: dict[str, Any] = {
        "profile": "explicit-typed-policy-r0-v1",
        "streams": ["1", "2", "3"],
        "kind": kind,
        "bounds_lifecycle": bounds,
        "mode": "matched" if bounds == "source-reference-population" else "population",
        "population": "11",
        "count": 1,
        "eligibility": [0],
    }
    if bounds == "independent-calibration-r0":
        draft["reference_rows"] = 9
    if kind == "soft":
        draft["parameter_laws"] = [
            {"node": 0, "path": ["matrix"], "family": "choice-r0", "choices": [-1.0, 1.0]}
        ]
    else:
        draft["locations"] = [
            {"node": 0, "kind": "native-variable", "variable": 0, "location": "native-value"}
            if family in ("native", "vector")
            else {"node": 0, "channels": [0]}
        ]
    return draft


@pytest.mark.parametrize("family", ["functional", "native", "vector", "converted"])
@pytest.mark.parametrize("bounds", ["source-reference-population", "independent-calibration-r0"])
def test_gp_policy_saved_session_four_runtimes_and_reference_choices(
    tmp_path: Path, family: str, bounds: str
) -> None:
    session = ExplorerSession(tmp_path)
    source = _source(session, family)
    before = _open_source(session, source)
    result = session.request(
        "sample_intervention_policy",
        {
            "policy_json": json.dumps(_draft(family, bounds)),
            "max_seconds": 30,
            "expected_episode_id": before.episode_id,
        },
    )
    assert session.task is not None
    assert session.task.recipe_json == before.recipe_json
    pair = result["intervention"]
    loaded = g.load_causal_pair(tmp_path / pair["path"])
    policy = p.validate_gp_policy_task(loaded.after, limits=source.limits)
    assert asdict(policy.source) == asdict(source)
    assert torch.equal(loaded.before.inputs, before.inputs)
    assert loaded.before.episode_id == before.episode_id
    assert policy.request.bounds_lifecycle == bounds
    assert policy.reference is not None
    if bounds == "source-reference-population":
        assert policy.reference.population.population_id == source.source.population_id
        assert policy.runtime.population.population_id == source.source.population_id
    else:
        assert policy.reference.population.population_id != source.source.population_id
        assert policy.runtime.population.population_id != policy.reference.population.population_id
    trace = session.request(
        "intervention_graph",
        {
            "indices": [15, 0],
            "expected_intervention_id": pair["after_id"],
            "max_seconds": 30,
        },
    )
    assert trace["after"]["kind"] == "sampled_gp_policy"
    assert trace["after"]["rows"] == [15, 0]
    if family == "functional" and bounds == "source-reference-population":
        reopened = ExplorerSession(tmp_path).request("open_intervention", {"path": pair["path"]})
        assert reopened["intervention"] == pair
        exported = session.request(
            "intervention_export", {"expected_intervention_id": pair["after_id"]}
        )
        with zipfile.ZipFile(io.BytesIO(base64.b64decode(exported["data"]))) as archive:
            assert "after.zip" in archive.namelist()
        for draft in (
            {**_draft(family, bounds), "profile": "taffy-selection-r0-laws-v1"},
            {**_draft(family, bounds), "reference_seed": 99},
        ):
            with pytest.raises(ValueError, match="failed"):
                session.request(
                    "sample_intervention_policy",
                    {"policy_json": json.dumps(draft), "max_seconds": 30},
                )
            assert session.task.episode_id == before.episode_id
            assert session.intervention is not None
            assert session.intervention.after.episode_id == pair["after_id"]
        session.request("open", {"archive": f"{pair['path']}/after.zip", "task_id": 37})
        replay = session.request("gp_root_replay", {"max_seconds": 30})
        assert replay["view"]["episode_id"] == pair["after_id"]
        with pytest.raises(ValueError, match="nested"):
            session.request(
                "sample_intervention_policy", {"policy_json": json.dumps(_draft(family, bounds))}
            )


@pytest.mark.parametrize("lifecycle", ["calibrated", "query"])
def test_gp_soft_policy_keeps_calibration_and_complete_query_source(
    tmp_path: Path, lifecycle: str
) -> None:
    session = ExplorerSession(tmp_path)
    source = _source(session, "functional", lifecycle)
    before = _open_source(session, source)
    result = session.request(
        "sample_intervention_policy",
        {
            "policy_json": json.dumps(
                _draft("functional", "source-reference-population", kind="soft")
            ),
            # Nested query custody is intentionally retained and fully validated.
            # This is a semantic test, not a 30-second runner-speed assertion.
            "max_seconds": 120,
        },
    )
    loaded = g.load_causal_pair(tmp_path / result["intervention"]["path"])
    policy = p.validate_gp_policy_task(loaded.after, limits=source.limits)
    assert asdict(policy.source) == asdict(source)
    assert isinstance(policy.runtime.base, (p.GPRootCalibration, p.GPRootCalibrationQuery))
    assert asdict(policy.runtime.base.calibration) == asdict(source.calibration)
    assert loaded.before.recipe_json == before.recipe_json
    assert policy.request.kind == "soft"
    assert policy.reference is None


def test_gp_policy_session_saves_json_native_pair(tmp_path: Path) -> None:
    session = ExplorerSession(tmp_path)
    source = _source(session, "functional")
    before = _open_source(session, source)
    result = session.request(
        "sample_intervention_policy",
        {
            "policy_json": json.dumps(_draft("functional", "source-reference-population")),
            "max_seconds": 30,
        },
    )
    pair = g.load_causal_pair(tmp_path / result["intervention"]["path"])
    card = p.compare_gp_policy_pair(pair.before, pair.after, limits=source.limits)
    assert json.loads(pair.card_json) == card
    assert card["selected"] == [0]
    assert card["pair_id"] == p.record_fingerprint(
        ("sampled-gp-policy-pair-v1", pair.before.episode_id, pair.after.episode_id)
    )
    assert session.task is not None
    assert session.task.episode_id == before.episode_id


def test_gp_policy_stale_actions_preserve_source_and_artifacts(tmp_path: Path) -> None:
    session = ExplorerSession(tmp_path)
    source = _source(session, "functional")
    before = _open_source(session, source)
    original_view = session.request("view", {})
    files = {
        path.relative_to(tmp_path): path.read_bytes()
        for path in tmp_path.rglob("*")
        if path.is_file()
    }
    for action in (
        "sample_intervention_policy",
        "gp_root_replay",
        "gp_root_controls",
        "gp_root_query",
        "gp_root_calibrate",
    ):
        with pytest.raises(ValueError, match="active dataset changed"):
            session.request(action, {"expected_episode_id": "stale"})
        assert session.task is not None
        assert session.task.episode_id == before.episode_id
        assert session.request("view", {}) == original_view
        assert {
            path.relative_to(tmp_path): path.read_bytes()
            for path in tmp_path.rglob("*")
            if path.is_file()
        } == files
