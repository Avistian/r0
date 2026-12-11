"""Online identity checks retain independent replay and reject altered provenance."""

import cProfile
import hashlib
import json
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, fields, replace
from decimal import ROUND_FLOOR, localcontext
from pathlib import Path
from typing import Any

import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p


def archived_reference(run: g.RunRequest, task_id: int, out: Path) -> p.TrainingTask:
    # The archive producer uses its independent generation/verification path;
    # it does not enter the online expected-plan scope under test.
    result = g.run_generation(replace(run, start=task_id, count=1), out)
    assert result.completed == 1
    assert result.failed == 0
    tasks = [task for archive in out.rglob("*.zip") for task in g.load_group(archive)]
    assert len(tasks) == 1
    return tasks[0]


def poison_completed_task(
    patch: pytest.MonkeyPatch,
    envelope: str,
    alter: Callable[[dict[str, Any]], None],
) -> None:
    original = p.TrainingTask.__post_init__

    def poisoned(task: p.TrainingTask) -> None:
        original(task)
        record = json.loads(task.recipe_json)
        if envelope in record:
            alter(record)
            object.__setattr__(task, "recipe_json", json.dumps(record))

    patch.setattr(p.TrainingTask, "__post_init__", poisoned)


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
def test_production_family_retains_receipts_and_independent_replay(
    family: str,
    tmp_path: Path,
) -> None:
    run = family_request(family)
    reference = archived_reference(run, 0, tmp_path)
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
    def poison(record: dict[str, Any]) -> None:
        record["family_sampling"]["shape"]["subgroup"]["features"] += 1

    poison_completed_task(monkeypatch, "family_sampling", poison)
    with pytest.raises(ValueError, match="different task or request"):
        g.generate_requested_task(family_request("graph/lin"), 0)


def test_observation_matching_remains_required(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    run = replace(
        request(),
        observation=g.ObservationRequest(
            p.MissingnessPlan("mcar", (0,), probability=0),
        ),
    )
    reference = archived_reference(run, 0, tmp_path)
    profile = cProfile.Profile()
    with profile:
        item = g.generate_requested_task(run, 0)
    assert item.task.recipe_json == reference.recipe_json
    assert constructions(profile) == 2

    def poison(record: dict[str, Any]) -> None:
        record["observation"]["seed"] += 1

    poison_completed_task(monkeypatch, "observation", poison)
    with pytest.raises(ValueError, match="different task or request"):
        g.generate_requested_task(run, 0)


def test_cross_request_plan_does_not_authorize_another_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run = request()
    foreign = g.generate_requested_task(replace(run, seed=run.seed + 1), 0).task
    original = p.TrainingTask.__post_init__

    def substitute(task: p.TrainingTask) -> None:
        original(task)
        if "construction_sampling" in json.loads(task.recipe_json):
            for field in fields(p.TrainingTask):
                object.__setattr__(task, field.name, getattr(foreign, field.name))

    monkeypatch.setattr(p.TrainingTask, "__post_init__", substitute)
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
def test_online_preserves_full_replay_without_rebuilding_expected_plan(
    variant: str,
    tmp_path: Path,
) -> None:
    run = request(variant)
    reference = archived_reference(run, 0, tmp_path)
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


@pytest.mark.parametrize("field", ["recipe", "ledger", "raw", "receipt", "seed", "task_id"])
def test_online_rejects_poisoned_generation_record(
    monkeypatch: pytest.MonkeyPatch, field: str
) -> None:
    # Fault injection at the generated-task boundary: none of these records may
    # become the expected plan, even when produced in the same generation call.
    def poisoned(record: dict[str, Any]) -> None:
        if field == "recipe":
            record["recipe"]["request"]["noise_scale"] = 0.125
        elif field == "ledger":
            record["recipe"]["final"][0]["digest"] = "0" * 64
        elif field == "raw":
            record["recipe"]["graph"]["raw"][0]["state_after"] = "0" * 64
        elif field == "receipt":
            record["construction_sampling"]["derived_seed"] += 1
        else:
            record[field] += 1

    with monkeypatch.context() as patch:
        poison_completed_task(patch, "construction_sampling", poisoned)
        with pytest.raises(ValueError, match="different task or request"):
            g.generate_requested_task(request(), 0)
    # A rejected call cannot leave an expectation for the next task.
    run = request()
    assert g.task_matches_request(g.generate_requested_task(run, 1).task, run)


def test_independent_replay_still_rejects_a_corrupted_reconstruction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = p.SampledGeometryGraph.__init__
    constructions_seen = 0

    def corrupt(self: p.SampledGeometryGraph, *args: Any, **kwargs: Any) -> None:
        nonlocal constructions_seen
        original(self, *args, **kwargs)
        constructions_seen += 1
        if constructions_seen == 2:
            # Corrupt the independently reconstructed named-stream result,
            # leaving the request-derived first construction untouched.
            object.__setattr__(self, "final", (self.initial[0], *self.final[1:]))

    monkeypatch.setattr(p.SampledGeometryGraph, "__init__", corrupt)
    with pytest.raises(ValueError, match="replay|stream"):
        g.generate_requested_task(request(), 0)
    assert constructions_seen == 2


def test_online_preserves_limits_and_standalone_corruption_checks() -> None:
    run = request()
    with pytest.raises(ValueError, match="limit"):
        g.generate_requested_task(replace(run, causal_limits=p.CausalLimits(nodes=1)), 0)
    task = g.generate_requested_task(run, 0).task
    record = json.loads(task.recipe_json)
    record["recipe"]["request"]["noise_scale"] = 0.125
    assert not g.task_matches_request(replace(task, recipe_json=json.dumps(record)), run)
    assert not g.task_matches_request(task, replace(run, seed=run.seed + 1))


def test_concurrent_requests_retain_task_identity_and_replay(tmp_path: Path) -> None:
    first = request()
    second = replace(first, seed=first.seed + 1)
    jobs = [(first, 0), (second, 1), (first, 1), (second, 0)]
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(g.generate_requested_task, run, task_id) for run, task_id in jobs]
        tasks = [future.result().task for future in futures]
    for index, ((run, task_id), task) in enumerate(zip(jobs, tasks, strict=True)):
        reference = archived_reference(run, task_id, tmp_path / str(index))
        assert task.recipe_json == reference.recipe_json
        assert torch.equal(task.inputs, reference.inputs)
        assert torch.equal(task.targets, reference.targets)
        assert g.task_matches_request(task, run)


def test_nonstandard_context_keeps_original_path(tmp_path: Path) -> None:
    run = request()
    with localcontext() as context:
        context.rounding = ROUND_FLOOR
        reference = archived_reference(run, 0, tmp_path)
        profile = cProfile.Profile()
        with profile:
            task = g.generate_requested_task(run, 0).task
        assert task.recipe_json == reference.recipe_json
        assert torch.equal(task.inputs, reference.inputs)
        assert constructions(profile) == 3


def test_large_public_provenance_keeps_original_path() -> None:
    # A legitimate public observation request exceeds the documented 8 MiB
    # snapshot budget without changing tensor dimensions or admission limits.
    run = replace(
        request(),
        observation=g.ObservationRequest(
            p.MissingnessPlan("mnar-latent", (0,)),
            latent=(0.0,) * 16,
            latent_provenance="declared-source:" + "x" * (8 * 1024**2),
        ),
    )
    profile = cProfile.Profile()
    with profile:
        task = g.generate_requested_task(run, 0).task
    assert constructions(profile) == 3
    assert g.task_matches_request(task, run)


def test_large_motif_metadata_falls_back_before_snapshot_encoding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entry = g.production_family_components()["graph/motif"]
    run = g.dataset_family_request(
        task=p.LinearRecipe(),
        shape=p.TabICLShapeOptions(
            min_features=64,
            max_features=64,
            max_seq_len=1024,
            min_train_size=0.5,
            max_train_size=0.5,
        ),
        mechanism=entry["mechanism"],
        causal_limits=p.CausalLimits(**entry["causal_limits"]),
        seed=173,
        count=1,
    )
    construction_count = snapshot_count = 0
    original_init = p.SampledGeometryGraph.__init__
    original_encode = json.JSONEncoder.iterencode

    def count_construction(self: p.SampledGeometryGraph, *args: Any, **kwargs: Any) -> None:
        nonlocal construction_count
        original_init(self, *args, **kwargs)
        construction_count += 1

    def count_snapshot(
        self: json.JSONEncoder, value: Any, _one_shot: bool = False
    ) -> Iterator[str]:
        nonlocal snapshot_count
        if type(value) in (g.RunRequest, p.SampledGeometryGraph):
            snapshot_count += 1
        return original_encode(self, value, _one_shot=_one_shot)

    # Count the public constructor and encoder boundaries instead of profiling
    # every scalar callback in this large regression fixture.
    with monkeypatch.context() as patch:
        patch.setattr(p.SampledGeometryGraph, "__init__", count_construction)
        patch.setattr(json.JSONEncoder, "iterencode", count_snapshot)
        task = g.generate_requested_task(run, 0).task
    # Retained original e0f564bb paired worker fixture: unchanged data and record
    # identity at the real motif workload that exceeded the 8 MiB snapshot cap.
    expected = {
        "inputs": "d0aa8c400edc35554ef8a4197637ef462cf8dae9411da978c08d40fb41686b4d",
        "targets": "8ce78364a52d95e745d491df26dddbd5f91934f403ccc4fd9b5451db3c8f3baa",
        "scores": "8ce78364a52d95e745d491df26dddbd5f91934f403ccc4fd9b5451db3c8f3baa",
        "context_indices": "c7d6c36772c5d7ba3e0925afabea9b3589dc3ead71c694a20239c9459f17cdd5",
        "query_indices": "4ce184bf344712de7c0cd2114b50d71d32b0c2117a49137e5da07411faa4780d",
    }
    for field, digest in expected.items():
        assert hashlib.sha256(getattr(task, field).numpy().tobytes()).hexdigest() == digest
    assert hashlib.sha256(task.recipe_json.encode()).hexdigest() == (
        "ec0cf6f1fff2ec55156833cdd22111e44f47dce039a37853d1812470469cb70d"
    )
    assert construction_count == 3
    assert snapshot_count == 0
    assert g.task_matches_request(task, run)


def test_context_changed_after_generation_rebuilds_expectation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = p.TrainingTask.__post_init__

    def change_context(task: p.TrainingTask) -> None:
        from decimal import getcontext

        original(task)
        if "construction_sampling" in json.loads(task.recipe_json):
            getcontext().prec = 29

    monkeypatch.setattr(p.TrainingTask, "__post_init__", change_context)
    with localcontext():
        profile = cProfile.Profile()
        with profile:
            g.generate_requested_task(request(), 0)
        assert constructions(profile) == 3
