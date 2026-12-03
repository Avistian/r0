"""Saved batch comparisons retain source identity through public Explorer actions."""

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.explorer import ExplorerSession


def original(session: ExplorerSession):
    functions = p.JointFunctionPrior(functions="lin")
    request = p.JointGraphRequest(
        p.LinearRecipe(rows=16, context_rows=8, features=2, signal_features=2, active_features=2),
        ((), (0,), (1,)),
        (1, 1, 1),
        ((0, 0), (1, 0)),
        ((2, 0),),
        calibration_rows=16,
        root_prior=p.JointRootPrior(families=("gaussian",), function=functions),
        function_prior=functions,
    )
    batch = p.sample_batch_graph_pass(
        request,
        pipeline_prior=p.JointPipelinePrior(),
        named_rng=np.random.default_rng(114),
        raw_rng=np.random.default_rng(115),
        calibration_rng=np.random.default_rng(116),
        fit_rng=np.random.default_rng(117),
    )
    source = p.BatchGraphRecipe(batch, 37, 41)
    result = session.request("generate", {"recipe": asdict(source), "seed": "37", "task_id": "41"})
    return source, result


def test_batch_guarded_comparison_sampling_and_stale_refusal(tmp_path: Path):
    session = ExplorerSession(tmp_path)
    source, baseline = original(session)
    explicit = session.request(
        "intervene",
        {
            "interventions_json": json.dumps([asdict(p.HardIntervention(0, (0,), (2.0,)))]),
            "mode": "matched",
            "population": 1,
            "max_seconds": 30,
        },
    )
    assert explicit["recipe_json"] == baseline["recipe_json"]
    draft = {
        "streams": ["9007199254740997", "9007199254740999"],
        "count": 1,
        "locations": [{"node": 0, "channels": [0], "location": "readout"}],
    }
    sampled = session.request(
        "sample_intervention_policy", {"policy_json": json.dumps(draft), "max_seconds": 30}
    )
    pair = sampled["intervention"]
    loaded = g.load_causal_pair(tmp_path / pair["path"])
    policy = p.recipe_from_dict(json.loads(loaded.after.recipe_json)["recipe"])
    assert isinstance(policy, p.SampledBatchPolicy)
    assert asdict(policy.source) == asdict(source)
    expected = p.sample_batch_intervention_policy(
        p.BatchInterventionPolicyRequest(
            source,
            (p.InterventionPolicyLocation(0, channels=(0,), location="readout"),),
            eligibility=(0,),
            count=1,
        ),
        selection_rng=np.random.default_rng(9007199254740997),
        value_rng=np.random.default_rng(9007199254740999),
    )
    assert policy.initial == expected.initial
    assert policy.interventions == expected.interventions
    assert session.task is not None
    assert loaded.before.recipe_json == session.task.recipe_json
    reopened = ExplorerSession(tmp_path).request(
        "open_intervention", {"path": pair["path"], "max_seconds": 30}
    )
    assert reopened["intervention"] == pair
    files = sorted(str(path) for path in tmp_path.rglob("*"))
    with pytest.raises(ValueError, match="changed in another view"):
        session.request(
            "sample_intervention_policy",
            {"expected_episode_id": "stale", "policy_json": json.dumps(draft)},
        )
    assert sorted(str(path) for path in tmp_path.rglob("*")) == files
    with pytest.raises(ValueError, match="changed in another view"):
        session.request("batch_replay", {"expected_episode_id": "stale"})
    assert sorted(str(path) for path in tmp_path.rglob("*")) == files
    opened = session.request("open", {"archive": pair["path"] + "/after.zip", "task_id": "41"})
    replayed = session.request(
        "batch_replay", {"expected_episode_id": opened["view"]["episode_id"], "max_seconds": 30}
    )
    assert replayed["recipe_json"] == opened["recipe_json"]


def test_typed_batch_guarded_policy_and_unsupported_lifecycle(tmp_path: Path):
    functions = p.JointFunctionPrior(
        functions="lin", matrix=p.JointMatrixPrior(families=("gaussian",))
    )
    roots = p.JointRootPrior(families=("gaussian",), function=functions)
    batch = p.sample_typed_batch_graph_pass(
        p.ConvertedGraphRequest(
            p.AttachmentGraphPrior(nodes=3),
            ((),),
            ("no", "yes"),
            rows=16,
            context_rows=8,
            calibration_rows=16,
            width_prior=p.JointWidthPrior(low=1, high=2),
            root_prior=roots,
            function_prior=functions,
            converter_prior=p.CategoricalConverterPrior(
                modes=("softmax_disc",), function=functions, embeddings=roots
            ),
        ),
        named_rng=np.random.default_rng(1),
        raw_rng=np.random.default_rng(2),
        calibration_rng=np.random.default_rng(3),
        fit_rng=np.random.default_rng(4),
    )
    source = p.TypedBatchGraphRecipe(batch, 37, 41)
    node = batch.plan.layout.spans[0][0][0]
    session = ExplorerSession(tmp_path)
    baseline = session.request(
        "generate", {"recipe": asdict(source), "seed": "37", "task_id": "41"}
    )
    draft = {"streams": [11, 13], "locations": [{"node": node, "channels": [0]}], "fraction": 0.1}
    result = session.request(
        "sample_intervention_policy", {"policy_json": json.dumps(draft), "max_seconds": 30}
    )
    pair = g.load_causal_pair(tmp_path / result["intervention"]["path"])
    assert pair.before.feature_schema == pair.after.feature_schema
    assert result["recipe_json"] == baseline["recipe_json"]
    for change in ({"mode": "population"}, {"streams": [True, 1]}, {"count": 100}):
        with pytest.raises(ValueError, match="failed"):
            session.request(
                "sample_intervention_policy",
                {"policy_json": json.dumps(draft | change), "max_seconds": 30},
            )
        assert session.intervention is not None
        assert session.intervention.after.episode_id == pair.after.episode_id


def test_observed_batch_refuses_plain_replay_and_policy_before_writes(tmp_path: Path):
    session = ExplorerSession(tmp_path)
    source, _ = original(session)
    observed = g.RunRequest(
        source,
        seed=37,
        start=41,
        count=1,
        group_size=1,
        max_seconds=30,
        max_bytes=8_000_000,
        observation=g.ObservationRequest(p.MissingnessPlan("mcar", (0,), probability=1.0)),
    )
    run = g.run_guarded(observed, tmp_path / "observed")
    assert run.returncode == 0, run.stderr
    archive = next((tmp_path / "observed").rglob("data-*.zip"))
    session.request("open", {"archive": str(archive.relative_to(tmp_path)), "task_id": "41"})
    active = session.task
    assert active is not None
    assert active.observation_truth is not None
    before = {str(path): path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}
    for action, data in (
        ("batch_replay", {}),
        (
            "intervene",
            {"interventions_json": json.dumps([asdict(p.HardIntervention(0, (0,), (2.0,)))])},
        ),
        (
            "sample_intervention_policy",
            {
                "policy_json": json.dumps(
                    {"streams": [11, 13], "locations": [{"node": 0, "channels": [0]}]}
                )
            },
        ),
    ):
        with pytest.raises(ValueError, match="observed|wrapped"):
            session.request(action, data)
        assert session.task is active
        assert {
            str(path): path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()
        } == before
