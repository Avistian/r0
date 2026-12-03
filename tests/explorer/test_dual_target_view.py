"""Paired diagnostic targets preserve original rows and public mapping semantics."""

import io
import json
import zipfile
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.explorer.lib.dual_target_actions import dual_target_action
from r0.modules.explorer.lib.dual_target_view import (
    export_dual_target_pair,
    inspect_dual_target_view,
)


def _saved(task: p.TrainingTask, path: Path) -> p.TrainingTask:
    record = json.loads(task.recipe_json)
    g.save_group(path, [(record["task_id"], task)], max_bytes=8 * 1024**2)
    return next(g.load_group(path))


def test_original_rows_exact_boundary_equality_and_empty_classes(tmp_path: Path) -> None:
    recipe = p.LinearRecipe(
        rows=16, context_rows=8, features=2, signal_features=2, active_features=2
    )
    task = _saved(p.generate_task(recipe, seed=3, task_id=5), tmp_path / "base.zip")
    threshold = float(task.targets[7])
    bounds = (threshold, float(task.targets.max()) + 1.0, float(task.targets.max()) + 2.0)
    before = task.targets.clone()
    result = inspect_dual_target_view(task, [7, 0, 7], boundaries=bounds)
    assert result["rows"] == [7, 0, 7]
    assert result["regression_values"] == [float(task.targets[i]) for i in [7, 0, 7]]
    assert result["class_indices"][0] == 1
    assert result["equality"] == "upper-class"
    assert result["class_counts"][-2:] == [0, 0]
    assert sum(result["class_counts"]) == len(task.inputs)
    assert torch.equal(before, task.targets)
    task.targets[15] += 0.1
    with pytest.raises(ValueError, match="original frozen replay"):
        inspect_dual_target_view(task, [7], boundaries=bounds)


def test_saved_dual_wrapper_retains_boundaries_and_original_source(tmp_path: Path) -> None:
    base = p.LinearRecipe(rows=16, context_rows=8)
    pair = p.generate_dual_targets(base, boundaries=(-1.0, 0.0, 1.0), seed=11, task_id=2)
    task = _saved(pair.classification, tmp_path / "dual.zip")
    result = inspect_dual_target_view(task, [15, 2])
    assert result["mode"] == "retained mapping"
    assert result["regression_source_task_id"] == pair.regression.source_task_id
    assert result["classification_episode_id"] == task.episode_id
    assert result["class_indices"] == [int(task.targets[i]) for i in [15, 2]]
    with pytest.raises(ValueError, match="cannot be overridden"):
        inspect_dual_target_view(task, [0], boundaries=(1.0,))
    with pytest.raises(ValueError, match="boundaries"):
        inspect_dual_target_view(task, [0], boundaries=(True,))


def test_export_contains_same_original_rows_and_separate_query_truth(tmp_path: Path) -> None:
    task = _saved(
        p.generate_task(p.LinearRecipe(rows=16, context_rows=8), seed=4, task_id=8),
        tmp_path / "base.zip",
    )
    data = export_dual_target_pair(task, boundaries=(0.0,))
    with zipfile.ZipFile(io.BytesIO(data)) as outer:
        mapping = json.loads(outer.read("mapping.json"))
        inputs: list[np.ndarray[Any, Any]] = []
        targets: list[np.ndarray[Any, Any]] = []
        for name in ("regression.zip", "classification.zip"):
            with zipfile.ZipFile(io.BytesIO(outer.read(name))) as bundle:
                with np.load(
                    io.BytesIO(bundle.read("predictor.npz")), allow_pickle=False
                ) as arrays:
                    assert "query_y" not in arrays.files
                    np.testing.assert_array_equal(
                        arrays["context_rows"], task.context_indices.numpy()
                    )
                    np.testing.assert_array_equal(arrays["query_rows"], task.query_indices.numpy())
                    inputs.append(arrays["query_x"].copy())
                with np.load(io.BytesIO(bundle.read("truth.npz")), allow_pickle=False) as arrays:
                    targets.append(arrays["targets"].copy())
        np.testing.assert_array_equal(inputs[0], inputs[1])
        np.testing.assert_array_equal(targets[0], task.targets.numpy())
        np.testing.assert_array_equal(targets[1], np.searchsorted([0.0], targets[0], side="right"))
        assert mapping["regression_episode_id"] == task.episode_id


def test_dual_transport_rejects_stale_episode_and_other_classifiers() -> None:
    task = p.generate_task(p.LinearRecipe(rows=16, context_rows=8), seed=2, task_id=0)
    with pytest.raises(ValueError, match="active dataset changed"):
        dual_target_action(task, "dual_target_export", {"expected_episode_id": "stale"})
    with pytest.raises(ValueError, match="original frozen replay"):
        export_dual_target_pair(replace(task, mechanism_json="{}"))
    with pytest.raises(ValueError, match="row indices"):
        inspect_dual_target_view(task, [16])
    classifier = p.generate_task(
        p.LinearRecipe(rows=16, context_rows=8, task_type="binary", classes=2), seed=2, task_id=0
    )
    with pytest.raises(ValueError, match="regression dataset"):
        inspect_dual_target_view(classifier, [0])
    with pytest.raises(ValueError, match="original frozen replay"):
        inspect_dual_target_view(replace(task, context_indices=task.context_indices.flip(0)), [0])


def test_spatial_dual_target_generates_opens_and_replays_in_explorer(tmp_path: Path) -> None:
    from r0.modules.explorer import ExplorerSession
    from r0.modules.explorer.lib.inspection import inspect_task

    session = ExplorerSession(tmp_path)
    result = session.request(
        "generate_training",
        {
            "request_json": Path("configs/generation/spatial-dual-target-cpu.json").read_text(),
            "seed": 29,
            "task_id": 0,
        },
    )
    assert session.task is not None
    task = session.task
    view = inspect_task(task)
    assert view["family"] == "dual-target-fixed-boundaries"
    assert not view.get("source_observations")
    assert view["dual_target"]["equality"] == "upper-class"
    assert (
        view["classification"]["observed_counts"]
        == torch.bincount(task.targets, minlength=len(task.classes)).numpy().tolist()
    )
    diagnostic = inspect_dual_target_view(task, [127, 0])
    assert diagnostic["class_indices"] == [int(task.targets[127]), int(task.targets[0])]
    assert result["view"]["episode_id"] == task.episode_id
    opened = session.request("open", {"archive": result["archive"], "task_id": 0})
    assert opened["view"]["episode_id"] == task.episode_id
    replayed = session.request("generate", {"record_json": task.recipe_json})
    assert replayed["view"]["episode_id"] == task.episode_id


def test_public_session_pair_inspection_and_export_are_read_only(tmp_path: Path) -> None:
    from r0.modules.explorer import ExplorerSession

    session = ExplorerSession(tmp_path)
    before = session.request(
        "generate", {"recipe": {"rows": 16, "context_rows": 8}, "seed": 2, "task_id": 0}
    )
    controls = {
        "indices": [0, 3],
        "boundaries": [-1.0, 0.0, 1.0],
        "expected_episode_id": before["view"]["episode_id"],
    }
    result = session.request("dual_target_view", controls)
    assert result["dual_target_view"]["rows"] == [0, 3]
    exported = session.request("dual_target_export", controls)
    assert exported["mime"] == "application/zip"
    assert session.request("view", {}) == before
    for action in ("dual_target_view", "dual_target_export"):
        with pytest.raises(ValueError, match="active dataset changed"):
            session.request(action, {**controls, "expected_episode_id": "stale"})
