"""Support policies use the real partitioned reference without refitting."""

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p


def support_source():
    skeleton = p.FunctionalCausalRecipe(
        p.LinearRecipe(rows=16, context_rows=8, features=2, signal_features=2, active_features=2),
        (
            p.FunctionalCausalNode(
                (), p.FrozenLinearFunction(((1.0,),)), p.JointRootBase("gaussian", 1)
            ),
            p.FunctionalCausalNode((0,), p.FrozenLinearFunction(((1000.0,),)), noise_scale=(0.2,)),
            p.FunctionalCausalNode((1,), p.FrozenLinearFunction(((3.0,),))),
        ),
        ((0, 0), (1, 0)),
        ((2, 0),),
    )
    return p.sample_parameterized_population_graph(
        skeleton,
        (
            (
                1,
                p.PopulationTreeParameterPrior(
                    base=p.PopulationTreePlan(rows=8),
                    population="support-only",
                    profile="tabicl-pinned-depth-count-v1",
                ),
            ),
        ),
        population="support-only",
        seed=37,
        task_id=41,
        parameter_rng=np.random.default_rng(1),
        input_rng=np.random.default_rng(2),
        target_rng=np.random.default_rng(3),
        backend_rng=np.random.default_rng(4),
    )


@pytest.mark.parametrize("mode", ["matched", "population"])
def test_support_reference_matches_partitioned_source_and_retains_fit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    tree = pytest.importorskip("sklearn.tree")
    source = support_source()
    fit_episode = p.generate_task(source, seed=37, task_id=41)
    seed, task_id = (43, 47) if mode == "population" else (37, 41)
    before = p.generate_task(source, seed=seed, task_id=task_id)
    torch.testing.assert_close(
        fit_episode.inputs[fit_episode.context_indices, :1],
        torch.tensor(source.fits[0].realization.inputs, dtype=torch.float64),
        rtol=0,
        atol=0,
    )
    ordinary = p.generate_task(
        p.FunctionalCausalRecipe(
            source.task,
            source.nodes,
            source.observed,
            source.target,
            source.limits,
        ),
        seed=seed,
        task_id=task_id,
    )
    assert float(ordinary.inputs[:, 0].min()) != float(before.inputs[:, 0].min())

    def forbidden(*args: Any, **kwargs: Any):
        raise AssertionError("support policy must retain its original fit")

    monkeypatch.setattr(tree.DecisionTreeRegressor, "fit", forbidden)
    request = p.TypedInterventionPolicyRequest(
        source,
        (2,),
        tuple(p.InterventionPolicyLocation(i, channels=(0,)) for i in (0, 1)),
        eligibility=(0, 1),
        count=2,
        mode=mode,
        population=11,
        bounds_lifecycle="source-reference-population",
        reference_rows=16,
        reference_seed=seed,
        reference_task_id=task_id,
    )
    policy = p.sample_typed_intervention_policy(
        request,
        selection_rng=np.random.default_rng(11),
        value_rng=np.random.default_rng(13),
        calibration_rng=np.random.default_rng(17),
    )
    assert asdict(policy.request.base) == asdict(source)
    if mode == "population":
        assert not torch.equal(
            before.inputs[before.context_indices, :1],
            fit_episode.inputs[fit_episode.context_indices, :1],
        )
    for i, bounds in enumerate(policy.bounds):
        assert bounds.minimum == (float(before.inputs[:, i].min()),)
        assert bounds.maximum == (float(before.inputs[:, i].max()),)
    assert any("support" in raw.owner for raw in policy.reference_raw)
    assert any("query" in raw.owner for raw in policy.reference_raw)
    assert any(raw.role == "support-query-split" for raw in policy.reference_raw)
    pair = p.generate_typed_policy_pair(policy, seed=seed, task_id=task_id)
    g.save_causal_pair(tmp_path / "pair", pair, max_bytes=8 * 1024**2)
    saved = g.load_causal_pair(tmp_path / "pair")
    torch.testing.assert_close(saved.before.inputs, before.inputs, rtol=0, atol=0)
    assert torch.equal(saved.after.context_indices, before.context_indices)
    assert p.explain_generation(saved.after, [15, 0])["rows"] == [15, 0]
    raw = json.loads(saved.after.recipe_json)["recipe"]
    assert p.recipe_from_dict(raw) == policy
    raw["reference_raw"][0]["values"][0] += 1
    with pytest.raises(ValueError, match="replay|raw|differ|reference|sequence"):
        p.recipe_from_dict(raw)


def test_support_reference_refuses_invalid_budget_and_reference_before_restore(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = support_source()
    request = p.TypedInterventionPolicyRequest(
        source,
        (2,),
        (p.InterventionPolicyLocation(0, channels=(0,)),),
        eligibility=(0,),
        count=1,
        bounds_lifecycle="source-reference-population",
        reference_rows=16,
        reference_seed=43,
        reference_task_id=47,
    )

    def forbidden(*args: Any, **kwargs: Any):
        raise AssertionError("source restored before reference/budget admission")

    monkeypatch.setattr(type(source.parameter_samples[0][1].initial_rng), "restore", forbidden)
    for key, value in (("reference_rows", 8), ("bounds_lifecycle", "independent-calibration-r0")):
        raw = json.loads(json.dumps(asdict(request)))
        raw[key] = value
        with pytest.raises(ValueError, match="support"):
            p.typed_intervention_policy_request_from_dict(raw)
    from dataclasses import replace

    limited = replace(request, raw_limits=p.RawDrawLimits(draws=1))
    streams = [np.random.default_rng(seed) for seed in (11, 13, 17)]
    before = [str(stream.bit_generator.state) for stream in streams]
    with pytest.raises(ValueError, match="limit|admission"):
        p.sample_typed_intervention_policy(
            limited,
            selection_rng=streams[0],
            value_rng=streams[1],
            calibration_rng=streams[2],
        )
    assert [str(stream.bit_generator.state) for stream in streams] == before


def test_support_soft_policy_preserves_original_fit_and_query_root() -> None:
    source = support_source()
    request = p.TypedInterventionPolicyRequest(
        source,
        (2,),
        kind="soft",
        eligibility=(1,),
        count=1,
        mode="matched",
        parameter_laws=(
            p.InterventionParameterLaw(
                1,
                ("outputs", "0", "trees", "0", "values"),
                "normal-r0",
                location=2.0,
                scale=0.1,
            ),
        ),
    )
    policy = p.sample_typed_intervention_policy(
        request,
        selection_rng=np.random.default_rng(11),
        value_rng=np.random.default_rng(13),
        calibration_rng=np.random.default_rng(17),
    )
    pair = p.generate_typed_policy_pair(policy, seed=43, task_id=47)
    assert asdict(policy.request.base) == asdict(source)
    assert policy.reference_raw == ()
    torch.testing.assert_close(pair.before.inputs[:, 0], pair.after.inputs[:, 0], rtol=0, atol=0)
    assert not torch.equal(pair.before.inputs[:, 1], pair.after.inputs[:, 1])
    assert p.recipe_from_dict(json.loads(pair.after.recipe_json)["recipe"]) == policy
