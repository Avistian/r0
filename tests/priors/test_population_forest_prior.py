"""Population-specific scalar oracles, support isolation and atomic fit custody."""

import importlib
import json
import math
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.priors.lib.generator_snapshot import snapshot_generator


@pytest.mark.parametrize(
    "engine",
    [np.random.PCG64, np.random.PCG64DXSM, np.random.Philox, np.random.SFC64, np.random.MT19937],
)
@pytest.mark.parametrize(
    "population", ["support-only", "batch-refit-reference", "mixed-independent"]
)
def test_population_laws_literal_stream_and_decode(
    engine: type[np.random.BitGenerator], population: str
):
    prior = p.PopulationForestSamplingParameterPrior(
        base=p.PopulationForestSamplingPlan(rows=1, input_width=4),
        population=population,
        laws=(
            (
                "family",
                p.FittedParameterLaw(
                    kind="categorical", values=("rf", "extra_trees"), probabilities=(0.25, 0.75)
                ),
            ),
            ("max_samples", p.FittedParameterLaw(kind="log-uniform", low=0.2, high=0.8)),
            ("max_features", p.FittedParameterLaw(kind="integer-uniform", low=1, high=4)),
        ),
    )
    oracle = np.random.Generator(engine(7))
    family = ("rf", "extra_trees")[int(oracle.choice(2, p=(0.25, 0.75)))]
    fraction = math.exp(float(oracle.uniform(math.log(0.2), math.log(0.8))))
    features = 1 + int(oracle.integers(4))
    rng = np.random.Generator(engine(7))
    sample = p.sample_population_tree_plan(prior, rng=rng)
    assert sample.plan == replace(
        prior.base, family=family, max_samples=fraction, max_features=features
    )
    assert snapshot_generator(rng) == snapshot_generator(oracle)
    assert p.sampled_population_plan_from_dict(json.loads(json.dumps(asdict(sample)))) == sample
    assert p.population_parameter_prior_from_dict(json.loads(json.dumps(asdict(prior)))) == prior
    data = json.loads(json.dumps(asdict(sample)))
    data["plan"]["max_features"] = 0.5
    with pytest.raises(ValueError, match="raw custody replay"):
        p.sampled_population_plan_from_dict(data)


@pytest.mark.parametrize("population", ["support-only", "batch-refit-reference"])
def test_episode_populations_cannot_sample_fitting_row_counts(population: str):
    with pytest.raises(ValueError, match="rows law is unused"):
        p.PopulationForestSamplingParameterPrior(
            population=population, laws=(("rows", p.FittedParameterLaw(values=(1,))),)
        )


def test_all_mixed_row_options_constrain_integer_bootstrap_counts():
    with pytest.raises(ValueError, match="max_samples"):
        p.PopulationForestSamplingParameterPrior(
            population="mixed-independent",
            laws=(
                ("rows", p.FittedParameterLaw(kind="integer-uniform", low=1, high=8)),
                ("max_samples", p.FittedParameterLaw(kind="categorical", values=(1, 2))),
            ),
        )


def test_nine_draw_receipt_and_one_row_mixed_population():
    law = p.FittedParameterLaw
    prior = p.PopulationForestSamplingParameterPrior(
        base=p.PopulationForestSamplingPlan(task="classification", input_width=4),
        population="mixed-independent",
        laws=(
            ("family", law(kind="categorical", values=("rf", "extra_trees"))),
            ("depth", law(kind="integer-uniform", low=1, high=3)),
            ("estimators", law(kind="integer-uniform", low=2, high=4)),
            ("rows", law(kind="integer-uniform", low=1, high=1)),
            ("classes", law(kind="integer-uniform", low=2, high=5)),
            (
                "classification_rule",
                law(kind="categorical", values=("probability_mean", "majority")),
            ),
            ("bootstrap", law(kind="categorical", values=("on", "off"))),
            ("max_samples", law(kind="categorical", values=("all",))),
            ("max_features", law(kind="categorical", values=(1, "sqrt", "all"))),
        ),
    )
    sample = p.sample_population_tree_plan(prior, rng=np.random.default_rng(5))
    assert len(sample.raw) == 9
    assert sample.plan.rows == 1
    assert p.sampled_population_plan_from_dict(json.loads(json.dumps(asdict(sample)))) == sample
    fit = p.fit_population_tree(
        sample.plan,
        population="mixed-independent",
        mixed=p.MixedFitPopulation(),
        input_rng=np.random.default_rng(1),
        target_rng=np.random.default_rng(2),
        backend_rng=np.random.default_rng(3),
    )
    assert len(fit.inputs) == 1
    assert p.population_fit_from_dict(asdict(fit)) == fit


def configuration() -> dict[str, Any]:
    raw = json.loads(Path("configs/generation/sampled-population-forest-cpu.json").read_text())
    return json.loads(raw["construction"]["controls_json"])


def construct(controls: dict[str, Any], rngs: list[np.random.Generator]):
    recipe = p.recipe_from_dict(controls["skeleton"])
    assert isinstance(recipe, p.FunctionalCausalRecipe)
    return p.sample_parameterized_population_graph(
        recipe,
        ((1, p.population_parameter_prior_from_dict(controls["fits"][0]["prior"])),),
        population="support-only",
        seed=7,
        task_id=9,
        parameter_rng=rngs[0],
        input_rng=rngs[1],
        target_rng=rngs[2],
        backend_rng=rngs[3],
    )


def test_query_append_leaves_support_fit_and_parameter_laws_unchanged():
    controls = configuration()
    a = construct(controls, [np.random.default_rng(i) for i in range(4)])
    controls["skeleton"]["task"]["rows"] += 20
    b = construct(controls, [np.random.default_rng(i) for i in range(4)])
    assert a.parameter_samples == b.parameter_samples
    assert a.fits == b.fits


def test_late_fit_failure_rolls_back_four_streams(monkeypatch: pytest.MonkeyPatch):
    def fail(*args: Any, **kwargs: Any):
        raise RuntimeError("forced failure after parameter draws")

    module = importlib.import_module("r0.modules.priors.lib.fitted_population_fit")
    monkeypatch.setattr(module, "fit_backend", fail)
    rngs = [np.random.default_rng(i) for i in range(4)]
    before = tuple(snapshot_generator(r) for r in rngs)
    with pytest.raises(RuntimeError, match="after parameter draws"):
        construct(configuration(), rngs)
    assert tuple(snapshot_generator(r) for r in rngs) == before


@pytest.mark.parametrize(
    "population", ["support-only", "batch-refit-reference", "mixed-independent"]
)
def test_task_parameter_identity_archive_resume(population: str, tmp_path: Path):
    controls = configuration()
    controls["population"] = population
    controls["mixed"] = (
        asdict(p.MixedFitPopulation()) if population == "mixed-independent" else None
    )
    prior = controls["fits"][0]["prior"]
    prior["population"] = population
    if population != "mixed-independent":
        prior["base"].pop("rows")
    request = g.request_from_dict(
        {
            "construction": {"controls_json": json.dumps(controls), "seed": 42},
            "seed": 29,
            "count": 4,
            "max_seconds": 60,
            "max_bytes": 16000000,
        }
    )
    run = g.run_guarded(request, tmp_path)
    assert run.returncode == 0, run.stderr
    saved = [t for archive in tmp_path.rglob("data-*.zip") for t in g.load_group(archive)]
    records = [json.loads(t.recipe_json)["recipe"] for t in saved]
    assert len(records) == 4
    assert len({r["fit_task_id"] for r in records}) == 4
    assert len({json.dumps(r["parameter_samples"]) for r in records}) == 4
    assert len({json.dumps(r["fits"][0]["realization"]["function"]) for r in records}) == 4
    for r in records:
        sampled = r["parameter_samples"][0][1]
        assert sampled["prior"]["population"] == population
        assert sampled["plan"] == r["fits"][0]["realization"]["plan"]
        assert sampled["prior"]["version"] == "population-forest-parameter-prior-r0-v1"
    repeat = g.run_guarded(request, tmp_path)
    assert repeat.returncode == 0, repeat.stderr
    assert repeat.summary is not None
    assert repeat.summary["generated"] == 0


@pytest.mark.parametrize("field", ["max_samples", "max_features"])
@pytest.mark.parametrize("population", [False, True])
def test_count_cannot_be_relabelled_as_fraction_in_parameter_receipt(field: str, population: bool):
    laws = ((field, p.FittedParameterLaw(values=(1,))),)
    if population:
        sampled = p.sample_population_tree_plan(
            p.PopulationForestSamplingParameterPrior(laws=laws), rng=np.random.default_rng(7)
        )
        decode = p.sampled_population_plan_from_dict
    else:
        sampled = p.sample_fitted_tree_plan(
            p.ForestSamplingParameterPrior(laws=laws), rng=np.random.default_rng(7)
        )
        decode = p.sampled_fitted_plan_from_dict
    data = json.loads(json.dumps(asdict(sampled)))
    data["plan"][field] = 1.0
    with pytest.raises(ValueError, match="raw custody replay"):
        decode(data)


def test_valid_fraction_sample_cannot_bind_a_count_fitted_graph():
    controls = configuration()
    controls["fits"][0]["prior"]["laws"] = [
        ["max_features", asdict(p.FittedParameterLaw(values=(1,)))]
    ]
    graph = construct(controls, [np.random.default_rng(i) for i in range(4)])
    original = graph.parameter_samples[0][1]
    fraction = p.sample_population_tree_plan(
        replace(original.prior, laws=(("max_features", p.FittedParameterLaw(values=(1.0,))),)),
        rng=original.initial_rng.restore(),
    )
    assert isinstance(fraction.plan, p.PopulationForestSamplingPlan)
    assert isinstance(original.plan, p.PopulationForestSamplingPlan)
    assert fraction.plan.max_features == original.plan.max_features
    assert type(fraction.plan.max_features) is float
    assert type(original.plan.max_features) is int
    with pytest.raises(ValueError, match="differs from actual fit"):
        replace(graph, parameter_samples=((1, fraction),))


def test_independent_graph_rejects_fraction_sample_bound_to_count_fit():
    recipe = p.recipe_from_dict(configuration()["skeleton"])
    assert isinstance(recipe, p.FunctionalCausalRecipe)
    prior = p.ForestSamplingParameterPrior(
        laws=(("max_samples", p.FittedParameterLaw(values=(1,))),)
    )
    graph = p.sample_parameterized_fitted_graph(
        recipe,
        ((1, prior),),
        parameter_rng=np.random.default_rng(1),
        prefix_rng=np.random.default_rng(2),
        input_rng=np.random.default_rng(3),
        target_rng=np.random.default_rng(4),
        backend_rng=np.random.default_rng(5),
    )
    original = graph.parameter_samples[0][1]
    fraction = p.sample_fitted_tree_plan(
        replace(original.prior, laws=(("max_samples", p.FittedParameterLaw(values=(1.0,))),)),
        rng=original.initial_rng.restore(),
    )
    with pytest.raises(ValueError, match="differs from actual fitted backend plan"):
        replace(graph, parameter_samples=((1, fraction),))
