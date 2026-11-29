"""Independent table/index oracles and counterfactual shared-population custody."""

import json
from dataclasses import asdict, replace

import numpy as np
import pytest
import torch

from r0.modules import priors as p
from r0.modules.priors.lib import shared_fit_backend as implementation
from r0.modules.priors.lib.fitted_tree_evaluation import fitted_output_scores
from r0.modules.priors.lib.representatives import record_fingerprint
from r0.modules.priors.lib.shared_fit_decoding import shared_population_graph_from_dict
from r0.modules.priors.lib.shared_fit_graph import (
    fit_shared_population_graph,
    shared_fit_parent_identity,
)
from r0.modules.priors.lib.shared_fit_population import (
    SharedFitPopulation,
    sample_shared_fit_population,
)
from r0.modules.priors.lib.shared_fit_resampling import (
    SharedFitResampling,
    SharedFitResamplingPrior,
)


def skeleton() -> p.FunctionalCausalRecipe:
    return p.FunctionalCausalRecipe(
        p.LinearRecipe(rows=32, context_rows=16, features=1, signal_features=1, active_features=1),
        (
            p.FunctionalCausalNode(
                (), p.FrozenLinearFunction(((1.0,),)), p.JointRootBase("ball", 1)
            ),
            p.FunctionalCausalNode((0,), p.FrozenLinearFunction(((1.0,),))),
            p.FunctionalCausalNode((0,), p.FrozenLinearFunction(((2.0,),))),
        ),
        ((0, 0),),
        ((2, 0),),
    )


def authored(task: str = "regression") -> SharedFitPopulation:
    return SharedFitPopulation(
        p.PopulationTreePlan(rows=16, task=task),
        tuple((float(i),) for i in range(16)),
        tuple((float(i % 2) if task == "classification" else float(i * i),) for i in range(16)),
        (0,),
        shared_fit_parent_identity(skeleton(), 1),
        "authored deterministic fixture",
    )


def test_shared_population_task_adapter_preserves_fits_without_refitting(
    monkeypatch: pytest.MonkeyPatch,
):
    graph = fit_shared_population_graph(
        skeleton(),
        authored(),
        ((1, p.PopulationTreePlan(rows=16)), (2, p.PopulationTreePlan(rows=16))),
        resampling=SharedFitResampling(rows=16),
        seed=4,
    )

    def forbidden(*args: object, **kwargs: object):
        raise AssertionError("task adapter must not refit a shared population")

    import r0.modules.priors.lib.shared_fit_graph as shared_graph

    monkeypatch.setattr(shared_graph, "fit_shared_backend", forbidden)
    changed = p.paired_recipe(graph, intervention="noise", value=0.5)
    assert isinstance(changed, p.SharedPopulationGraph)
    assert changed.task.noise_ratio == 0.5
    assert changed.limits == graph.limits
    assert changed.fits == graph.fits
    assert changed.population == graph.population
    before = p.generate_task(graph, seed=31, task_id=4)
    after = p.generate_task(changed, seed=31, task_id=4)
    assert torch.equal(before.inputs, after.inputs)
    assert not torch.equal(before.targets, after.targets)
    restored = p.recipe_from_dict(json.loads(after.recipe_json)["recipe"])
    assert restored == changed


@pytest.mark.parametrize("mode", ["full", "shared-bootstrap", "independent-bootstrap"])
@pytest.mark.parametrize("task", ["regression", "classification"])
def test_shared_rows_indices_and_backend_seed_streams_match_independent_oracle(
    mode: str, task: str
):
    pool = authored(task)
    plan = p.PopulationTreePlan(rows=16, task=task)
    graph = fit_shared_population_graph(
        skeleton(),
        pool,
        ((1, plan), (2, plan)),
        resampling=SharedFitResampling(mode, 16, 67),
        seed=19,
    )
    for fit in graph.fits:
        key = fit.node if mode == "independent-bootstrap" else 0
        oracle = np.random.default_rng(np.random.SeedSequence([67, 0x534652, key]))
        expected = (
            tuple(range(16)) if mode == "full" else tuple(map(int, oracle.integers(16, size=16)))
        )
        assert fit.indices == expected
        assert fit.inputs == tuple(pool.inputs[i] for i in expected)
        assert fit.targets == tuple(pool.targets[i] for i in expected)
        assert fit.population_identity == pool.identity
    assert graph.fits[0].backend_seeds != graph.fits[1].backend_seeds
    assert (graph.fits[0].indices == graph.fits[1].indices) == (mode != "independent-bootstrap")


@pytest.mark.parametrize("family", ["dt", "extra_trees", "rf", "gbdt"])
def test_replay_no_refit_and_families(family: str, monkeypatch: pytest.MonkeyPatch):
    graph = fit_shared_population_graph(
        skeleton(),
        authored(),
        ((1, p.PopulationTreePlan(rows=16, family=family)), (2, p.PopulationTreePlan(rows=16))),
        resampling=SharedFitResampling(rows=16),
        seed=4,
    )

    def forbidden(*args: object, **kwargs: object):
        raise AssertionError("replay invoked fitting")

    monkeypatch.setattr(implementation, "fit_backend", forbidden)
    replay = shared_population_graph_from_dict(asdict(graph))
    assert replay == graph
    assert replay.runtime.nodes[1].function == graph.fits[0].function


def test_sampled_pool_coherent_mutation_still_fails_raw_custody():
    pool = sample_shared_fit_population(
        p.PopulationTreePlan(rows=16),
        p.MixedFitPopulation(categorical_fraction=(0, 0)),
        seed=17,
        parent_identity=shared_fit_parent_identity(skeleton(), 1),
        provenance="r0 sampled mixture",
    )
    with pytest.raises(ValueError, match="raw custody"):
        replace(pool, targets=tuple((row[0] + 1,) for row in pool.targets))
    oracle = np.random.default_rng(np.random.SeedSequence([17, 0x534650, 1]))
    assert pool.targets == tuple(tuple(map(float, row)) for row in oracle.standard_normal((16, 1)))


def test_incompatible_parent_and_resource_admission_precede_fit(monkeypatch: pytest.MonkeyPatch):
    def forbidden(*args: object, **kwargs: object):
        raise AssertionError("invalid request reached backend")

    monkeypatch.setattr(implementation, "fit_backend", forbidden)
    plan = p.PopulationTreePlan(rows=16)
    with pytest.raises(ValueError, match="parent"):
        fit_shared_population_graph(
            skeleton(),
            replace(authored(), parent_identity="a" * 64),
            ((1, plan), (2, plan)),
            resampling=SharedFitResampling(rows=16),
            seed=0,
        )
    tiny = replace(skeleton(), limits=p.CausalLimits(parameters=100))
    with pytest.raises(ValueError, match="limit"):
        fit_shared_population_graph(
            tiny,
            authored(),
            ((1, plan), (2, plan)),
            resampling=SharedFitResampling(rows=16),
            seed=0,
        )


def test_sampled_resampling_joint_choice_is_retained_and_replayed():
    prior = SharedFitResamplingPrior((("full", 16), ("shared-bootstrap", 16)), (0.0, 1.0))
    policy = prior.sample(11)
    graph = fit_shared_population_graph(
        skeleton(),
        authored(),
        ((1, p.PopulationTreePlan(rows=16)), (2, p.PopulationTreePlan(rows=16))),
        resampling=policy,
        seed=3,
        resampling_prior=prior,
    )
    assert graph.resampling.mode == "shared-bootstrap"
    assert shared_population_graph_from_dict(asdict(graph)) == graph
    with pytest.raises(ValueError, match="prior"):
        replace(graph, resampling=replace(policy, mode="full"))


def test_receipt_mutations_reject():
    graph = fit_shared_population_graph(
        skeleton(),
        authored(),
        ((1, p.PopulationTreePlan(rows=16)), (2, p.PopulationTreePlan(rows=16))),
        resampling=SharedFitResampling(rows=16),
        seed=0,
    )
    changed = replace(graph.fits[0], population_identity="f" * 64)
    with pytest.raises(ValueError, match="receipt"):
        replace(graph, fits=(changed, graph.fits[1]))
    with pytest.raises(ValueError, match="classification"):
        replace(authored("classification"), targets=((2.0,),) * 16)


def test_shared_outer_indices_do_not_replace_backend_internal_bootstrap():
    plans = tuple(
        (i, p.PopulationForestSamplingPlan(rows=16, bootstrap=bootstrap))
        for i, bootstrap in ((1, False), (2, True))
    )
    graph = fit_shared_population_graph(
        skeleton(),
        authored(),
        plans,
        resampling=SharedFitResampling("shared-bootstrap", 16, 7),
        seed=3,
    )
    assert graph.fits[0].indices == graph.fits[1].indices
    assert json.loads(graph.fits[0].backend_parameters[0])["bootstrap"] is False
    assert json.loads(graph.fits[1].backend_parameters[0])["bootstrap"] is True


def test_deep_best_split_fit_recovers_authored_table_independent_predictions():
    plan = p.PopulationTreePlan(rows=16, depth=20, splitter="best")
    graph = fit_shared_population_graph(
        skeleton(),
        authored(),
        ((1, plan), (2, plan)),
        resampling=SharedFitResampling(rows=16),
        seed=3,
    )
    inputs = torch.arange(16, dtype=torch.float64).reshape(-1, 1)
    for fit in graph.fits:
        assert isinstance(fit.function, p.FrozenFittedTreeFunction)
        scores = fitted_output_scores(fit.function.outputs[0], inputs)
        torch.testing.assert_close(scores, inputs.square(), rtol=0, atol=0)


def test_coherent_table_receipt_identity_edits_fail_unchanged_raw_draws():
    pool = sample_shared_fit_population(
        p.PopulationTreePlan(rows=16),
        p.MixedFitPopulation(categorical_fraction=(0, 0)),
        seed=17,
        parent_identity=shared_fit_parent_identity(skeleton(), 1),
        provenance="synthetic",
    )
    graph = fit_shared_population_graph(
        skeleton(),
        pool,
        ((1, p.PopulationTreePlan(rows=16)), (2, p.PopulationTreePlan(rows=16))),
        resampling=SharedFitResampling(rows=16),
        seed=3,
    )
    payload = asdict(graph)
    targets = tuple((row[0] + 1,) for row in pool.targets)
    payload["population"]["targets"] = targets
    identity = record_fingerprint(payload["population"])
    for fit in payload["fits"]:
        fit["targets"] = targets
        fit["population_identity"] = identity
    with pytest.raises(ValueError, match="raw custody"):
        shared_population_graph_from_dict(payload)
