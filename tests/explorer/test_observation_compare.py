"""Observation severity compares one retained source without mutating its task."""

from dataclasses import asdict
from pathlib import Path

import torch

from r0.modules import priors as p
from r0.modules.explorer.lib.observation_compare import compare_observation_view


def test_same_source_extreme_masks_have_exact_counts_and_hidden_query_labels() -> None:
    source = p.generate_task(
        p.LinearRecipe(rows=16, context_rows=8, features=3, signal_features=3, active_features=2),
        seed=3,
        task_id=4,
    )
    task = p.observe_missingness(source, p.MissingnessPlan("mcar", (0,), probability=0), seed=7)
    before = task.inputs.clone()
    result = compare_observation_view(
        task,
        asdict(p.MissingnessPlan("mcar", (0,), probability=1)),
        [int(task.context_indices[0]), int(task.query_indices[0])],
        seed=7,
    )
    assert result["source_episode_id"] == source.episode_id
    assert result["before"]["counts"][0]["missing"] == 0
    assert result["after"]["counts"][0]["missing"] == 16
    assert result["after"]["counts"][0]["finite_changed"] == 0
    assert result["after"]["counts"][1]["finite_changed"] == 0
    assert result["after"]["inputs"][0][0] is None
    assert result["after"]["context_targets"][1] is None
    assert result["privileged"]["clean_inputs"][0] == [
        float(v) for v in source.inputs[result["rows"][0]]
    ]
    assert torch.equal(task.inputs, before)


def test_retained_ordered_pipeline_replays_and_changed_noise_is_explicit(tmp_path: Path) -> None:
    import json
    from dataclasses import replace
    from pathlib import Path

    from r0.modules import generation as g
    from r0.modules.explorer.lib.observation_compare import observation_compare_draft

    request = replace(
        g.load_request(Path("configs/generation/ordered-observation-cpu.json")), count=1
    )
    with g.OnlineDatasetStream(request, workers=1) as stream:
        item = next(stream)
        task = item.task
        draft = observation_compare_draft(task)
        result = compare_observation_view(task, draft["document"], [0, 15], seed=int(draft["seed"]))
        assert result["before"] == result["after"]
        assert result["before"]["counts"][0]["finite_changed"] == 16
        assert result["before"]["counts"][1]["finite_changed"] == 0
        g.save_group(tmp_path / "task.zip", [(item.task_id, task)], max_bytes=8 * 1024**2)
        loaded = next(iter(g.load_group(tmp_path / "task.zip")))
        assert (
            compare_observation_view(loaded, draft["document"], [0, 15], seed=int(draft["seed"]))
            == result
        )
        json.dumps(result, allow_nan=False)
        edited = json.loads(json.dumps(draft["document"]))
        edited["stages"][0]["controls"]["specs"][0]["parameters"][0][1] = 2.0
        alternative = compare_observation_view(task, edited, [0, 15], seed=int(draft["seed"]))
        assert alternative["after"]["inputs"] != result["after"]["inputs"]
        assert alternative["before"] == result["before"]
        assert alternative["source_episode_id"] == result["source_episode_id"]
        stream.acknowledge(item.task_id, used_for_training=False)


def test_mar_and_mnar_controls_use_public_semantics_and_missing_driver_refuses() -> None:
    import pytest

    source = p.generate_task(p.LinearRecipe(rows=16, context_rows=8), seed=3, task_id=4)
    for plan in (
        p.MissingnessPlan("mar", (0,), drivers=(1,), coefficients=(1.0,), intercept=1000),
        p.MissingnessPlan("mnar-self", (0,), intercept=-1000),
        p.MissingnessPlan("mnar-target", (0,), intercept=1000),
    ):
        view = compare_observation_view(source, asdict(plan), [0, 1], seed=7)
        assert view["after"]["counts"][0]["missing"] == (0 if plan.intercept < 0 else 16)
        assert view["after"]["counts"][1]["missing"] == 0
        assert compare_observation_view(source, asdict(plan), [0, 1], seed=7) == view
    with pytest.raises(ValueError, match="retained validated latent driver"):
        compare_observation_view(
            source, asdict(p.MissingnessPlan("mnar-latent", (0,))), [0], seed=7
        )


def test_projection_and_retyped_columns_do_not_claim_value_correspondence() -> None:
    import pytest

    stage_type = getattr(p, "ColumnProjectionObservationStage", None)
    plan_type = getattr(p, "ColumnProjectionPlan", None)
    if stage_type is None or plan_type is None:
        pytest.skip(
            "This published backend lacks public column projection; qualified on full backend"
        )
    source = p.generate_task(p.LinearRecipe(rows=16, context_rows=8), seed=3, task_id=4)
    sequence = p.ObservationSequence((stage_type(plan_type((1, 0))),))
    view = compare_observation_view(source, p.observation_sequence_record(sequence), [0], seed=7)
    assert view["after"]["clean_comparison_available"] is False
    assert all(c["finite_changed"] is None for c in view["after"]["counts"])
    assert view["after"]["inputs"][0] == [float(source.inputs[0, 1]), float(source.inputs[0, 0])]


def test_retained_latent_driver_and_corrupt_source_validation() -> None:
    from dataclasses import replace

    import pytest

    source = p.generate_task(p.LinearRecipe(rows=16, context_rows=8), seed=3, task_id=4)
    plan = p.MissingnessPlan("mnar-latent", (0,), intercept=1000)
    task = p.observe_missingness(
        source, plan, seed=7, latent=source.inputs[:, 1].clone(), latent_provenance="original x1"
    )
    view = compare_observation_view(task, asdict(plan), [0, 1], seed=7)
    assert view["before"] == view["after"]
    assert view["privileged"]["latent_driver_reused"] is True
    corrupted = task.inputs.clone()
    corrupted[0, 1] += 1
    with pytest.raises(ValueError, match="observation values or mask differ"):
        compare_observation_view(replace(task, inputs=corrupted), asdict(plan), [0], seed=7)


def test_session_comparison_is_read_only_and_refuses_stale_view(tmp_path: Path) -> None:
    import pytest

    from r0.modules import generation as g
    from r0.modules.explorer import ExplorerSession

    source = p.generate_task(p.LinearRecipe(rows=16, context_rows=8), seed=3, task_id=4)
    g.save_group(tmp_path / "source.zip", [(4, source)], max_bytes=8 * 1024**2)
    session = ExplorerSession(tmp_path)
    session.request("open", {"archive": "source.zip", "task_id": 4})
    before = session.request("view", {})
    files = {f.name: (f.read_bytes(), f.stat().st_mtime_ns) for f in tmp_path.iterdir()}
    controls = {
        "document": asdict(p.MissingnessPlan("mcar", (0,), probability=1)),
        "indices": [0, 1],
        "seed": "7",
        "expected_episode_id": source.episode_id,
    }
    result = session.request("observation_compare", controls)["observation_compare"]
    assert result["after"]["counts"][0]["missing"] == 16
    assert (
        session.request("observation_compare", {"draft": True})["observation_compare"]["document"][
            "mode"
        ]
        == "mcar"
    )
    for payload in (
        {**controls, "expected_episode_id": "stale"},
        {"draft": True, "expected_episode_id": "stale"},
    ):
        with pytest.raises(ValueError, match="active dataset changed"):
            session.request("observation_compare", payload)
    with pytest.raises(ValueError, match="valid column and seed"):
        session.request("observation_compare", {**controls, "seed": True})
    assert session.request("view", {}) == before
    assert {f.name: (f.read_bytes(), f.stat().st_mtime_ns) for f in tmp_path.iterdir()} == files


def test_unobserved_source_tampering_and_false_limits_refuse() -> None:
    from dataclasses import replace
    from typing import Any, cast

    import pytest

    source = p.generate_task(p.LinearRecipe(rows=16, context_rows=8), seed=3, task_id=4)
    plan = asdict(p.MissingnessPlan("mcar", (0,), probability=0))
    changed = source.inputs.clone()
    changed[0, 0] += 1
    with pytest.raises(ValueError, match="frozen replay"):
        compare_observation_view(replace(source, inputs=changed), plan, [0], seed=7)
    with pytest.raises(ValueError, match="CausalLimits"):
        compare_observation_view(source, plan, [0], seed=7, limits=cast(Any, False))
