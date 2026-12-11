"""Online identity checks retain independent replay and reject altered provenance."""

import cProfile
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from decimal import ROUND_FLOOR, localcontext
from typing import Any

import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.generation.lib.requests import generate_requested


def request(variant: str = "geometry") -> g.RunRequest:
    task = p.LinearRecipe(rows=16, context_rows=8, features=2, signal_features=2, active_features=2)
    controls = {
        "topology": "geometry",
        "task": asdict(task),
        "nodes": 3,
        "offset": 0.0,
        "calibration_rows": 4,
        "root_families": ["gaussian"],
        "function_prior": asdict(
            p.JointFunctionPrior(functions="lin", matrix=p.JointMatrixPrior(families=("gaussian",)))
        ),
        "subsample": True,
        "width_prior": asdict(p.JointWidthPrior(low=1, high=3)),
        "noise_scale": 0.0,
    }
    if variant in ("attachment", "motif", "chain-skip"):
        prior = {
            "attachment": p.AttachmentGraphPrior(nodes=3),
            "motif": p.MotifGraphPrior(depth=1),
            "chain-skip": p.ChainSkipGraphPrior(nodes=3),
        }[variant]
        controls.pop("nodes")
        controls.pop("offset")
        controls.update(topology=variant + "-geometry", topology_prior=asdict(prior))
    elif variant == "pipeline":
        controls["pipeline_prior"] = asdict(p.JointPipelinePrior())
    elif variant == "parents":
        controls["composition"] = asdict(p.ParentCompositionPrior(source="tabiclv2"))
    return g.request_from_dict(
        {
            "construction": asdict(
                g.per_task_construction(g.GraphConstruction(json.dumps(controls), 42))
            ),
            "seed": 29,
            "count": 2,
            "max_seconds": 60,
            "max_bytes": 16000000,
        }
    )


def constructions(profile: cProfile.Profile) -> int:
    return sum(
        s.callcount
        for s in profile.getstats()
        if not isinstance(s.code, str)
        and s.code.co_filename.endswith("/geometry_graph_sampling.py")
        and s.code.co_name == "sample_geometry_graph"
    )


def family_request(family: str) -> g.RunRequest:
    entry = g.production_family_components()[family]
    return g.dataset_family_request(
        task=p.LinearRecipe(),
        shape=p.TabICLShapeOptions(
            min_features=2,
            max_features=2,
            max_seq_len=16,
            min_train_size=0.5,
            max_train_size=0.5,
        ),
        mechanism=entry["mechanism"],
        seed=2,
        count=2,
        causal_limits=p.CausalLimits(**entry["causal_limits"]),
    )


@pytest.mark.parametrize("family", ["graph/lin", "graph/em"])
def test_production_family_retains_receipts_and_independent_replay(family: str) -> None:
    run = family_request(family)
    reference = generate_requested(run, 0)
    profile = cProfile.Profile()
    with profile:
        task = g.generate_requested_task(run, 0).task
    assert task.recipe_json == reference.recipe_json
    assert torch.equal(task.inputs, reference.inputs)
    assert torch.equal(task.targets, reference.targets)
    assert constructions(profile) == 2
    profile = cProfile.Profile()
    with profile:
        assert g.task_matches_request(task, run)
    assert constructions(profile) == 1


def test_nested_family_receipt_corruption_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    import r0.modules.generation.lib.online_stream as online

    original = online.generate_requested

    def poison(run: g.RunRequest, task_id: int) -> p.TrainingTask:
        task = original(run, task_id)
        record = json.loads(task.recipe_json)
        record["family_sampling"]["shape"]["subgroup"]["features"] += 1
        return replace(task, recipe_json=json.dumps(record))

    monkeypatch.setattr(online, "generate_requested", poison)
    with pytest.raises(ValueError, match="different task or request"):
        g.generate_requested_task(family_request("graph/lin"), 0)


def test_observation_matching_remains_required(monkeypatch: pytest.MonkeyPatch) -> None:
    import r0.modules.generation.lib.online_stream as online

    run = replace(
        request(),
        observation=g.ObservationRequest(
            p.MissingnessPlan("mcar", (0,), probability=0),
        ),
    )
    reference = generate_requested(run, 0)
    profile = cProfile.Profile()
    with profile:
        item = g.generate_requested_task(run, 0)
    assert item.task.recipe_json == reference.recipe_json
    assert constructions(profile) == 2
    original = online.generate_requested

    def poison(run: g.RunRequest, task_id: int) -> p.TrainingTask:
        task = original(run, task_id)
        record = json.loads(task.recipe_json)
        record["observation"]["seed"] += 1
        return replace(task, recipe_json=json.dumps(record))

    monkeypatch.setattr(online, "generate_requested", poison)
    with pytest.raises(ValueError, match="observation metadata or identity differs"):
        g.generate_requested_task(run, 0)


def test_cross_request_plan_does_not_authorize_another_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import r0.modules.generation.lib.online_stream as online

    original = online.generate_requested

    def substitute(run: g.RunRequest, task_id: int) -> p.TrainingTask:
        return original(replace(run, seed=run.seed + 1), task_id)

    monkeypatch.setattr(online, "generate_requested", substitute)
    with pytest.raises(ValueError, match="different task or request"):
        g.generate_requested_task(request(), 0)


@pytest.mark.parametrize(
    "variant",
    [
        "geometry",
        "attachment",
        "motif",
        "chain-skip",
        "pipeline",
        "parents",
    ],
)
def test_online_preserves_full_replay_without_rebuilding_expected_plan(variant: str) -> None:
    run = request(variant)
    reference = generate_requested(run, 0)
    profile = cProfile.Profile()
    with profile:
        task = g.generate_requested_task(run, 0).task
    assert task.recipe_json == reference.recipe_json
    for field in ("inputs", "targets", "scores", "context_indices", "query_indices"):
        assert torch.equal(getattr(task, field), getattr(reference, field))
    # Construction and independent complete replay both remain; only the
    # redundant online expected-plan construction disappears.
    assert constructions(profile) == 2
    profile = cProfile.Profile()
    with profile:
        assert g.task_matches_request(task, run)
    assert constructions(profile) == 1


@pytest.mark.parametrize("field", ["recipe", "ledger", "receipt", "seed", "task_id"])
def test_online_rejects_poisoned_generation_record(
    monkeypatch: pytest.MonkeyPatch, field: str
) -> None:
    # Fault injection at the generated-task boundary: none of these records may
    # become the expected plan, even when produced in the same generation call.
    import r0.modules.generation.lib.online_stream as online

    original = online.generate_requested

    def poisoned(run: g.RunRequest, task_id: int) -> p.TrainingTask:
        task = original(run, task_id)
        record = json.loads(task.recipe_json)
        if field == "recipe":
            record["recipe"]["request"]["noise_scale"] = 0.125
        elif field == "ledger":
            record["recipe"]["final"][0]["digest"] = "0" * 64
        elif field == "receipt":
            record["construction_sampling"]["derived_seed"] += 1
        else:
            record[field] += 1
        return replace(task, recipe_json=json.dumps(record))

    with monkeypatch.context() as patch:
        patch.setattr(online, "generate_requested", poisoned)
        with pytest.raises(ValueError, match="different task or request"):
            g.generate_requested_task(request(), 0)
    # A rejected call cannot leave an expectation for the next task.
    run = request()
    assert g.task_matches_request(g.generate_requested_task(run, 1).task, run)


def test_independent_replay_still_rejects_a_corrupted_reconstruction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = p.SampledGeometryGraph._reconstruct  # pyright: ignore[reportPrivateUsage]

    def corrupt(self: p.SampledGeometryGraph, controls: Any) -> p.SampledGeometryGraph:
        rebuilt = original(self, controls)
        return replace(rebuilt, final=rebuilt.initial)

    monkeypatch.setattr(p.SampledGeometryGraph, "_reconstruct", corrupt)
    with pytest.raises(ValueError, match="differs from complete replay"):
        g.generate_requested_task(request(), 0)


def test_online_preserves_limits_and_standalone_corruption_checks() -> None:
    run = request()
    with pytest.raises(ValueError, match="limit"):
        g.generate_requested_task(replace(run, causal_limits=p.CausalLimits(nodes=1)), 0)
    task = g.generate_requested_task(run, 0).task
    record = json.loads(task.recipe_json)
    record["recipe"]["request"]["noise_scale"] = 0.125
    assert not g.task_matches_request(replace(task, recipe_json=json.dumps(record)), run)
    assert not g.task_matches_request(task, replace(run, seed=run.seed + 1))


def test_concurrent_requests_retain_task_identity_and_replay() -> None:
    first = request()
    second = replace(first, seed=first.seed + 1)
    jobs = [(first, 0), (second, 1), (first, 1), (second, 0)]
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(g.generate_requested_task, run, task_id) for run, task_id in jobs]
        tasks = [future.result().task for future in futures]
    for (run, task_id), task in zip(jobs, tasks, strict=True):
        reference = generate_requested(run, task_id)
        assert task.recipe_json == reference.recipe_json
        assert torch.equal(task.inputs, reference.inputs)
        assert torch.equal(task.targets, reference.targets)
        assert g.task_matches_request(task, run)


def test_nonstandard_context_and_large_snapshots_keep_original_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import r0.modules.generation.lib.expected_plan as plans

    run = request()
    with localcontext() as context:
        context.rounding = ROUND_FLOOR
        reference = generate_requested(run, 0)
        profile = cProfile.Profile()
        with profile:
            task = g.generate_requested_task(run, 0).task
        assert task.recipe_json == reference.recipe_json
        assert torch.equal(task.inputs, reference.inputs)
        assert constructions(profile) == 3
    # The optimization budget only disables reuse, never dataset admission.
    monkeypatch.setattr(plans, "_SNAPSHOT_CHARS", 1)
    profile = cProfile.Profile()
    with profile:
        task = g.generate_requested_task(run, 0).task
    assert constructions(profile) == 3
    assert g.task_matches_request(task, run)


def test_context_changed_after_generation_rebuilds_expectation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import r0.modules.generation.lib.online_stream as online

    original = online.generate_requested

    def change_context(run: g.RunRequest, task_id: int) -> p.TrainingTask:
        from decimal import getcontext

        task = original(run, task_id)
        getcontext().prec = 29
        return task

    monkeypatch.setattr(online, "generate_requested", change_context)
    with localcontext():
        profile = cProfile.Profile()
        with profile:
            g.generate_requested_task(request(), 0)
        assert constructions(profile) == 3
