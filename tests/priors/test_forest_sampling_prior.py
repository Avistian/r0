"""Literal parameter-stream oracles and whole-support compatibility admission."""

import json
import math
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.priors.lib.generator_snapshot import snapshot_generator


@pytest.mark.parametrize(
    "engine",
    [np.random.PCG64, np.random.PCG64DXSM, np.random.Philox, np.random.SFC64, np.random.MT19937],
)
def test_literal_laws_replay_and_stream_advancement(engine: type[np.random.BitGenerator]):
    prior = p.ForestSamplingParameterPrior(
        base=p.ForestSamplingPlan(input_width=4),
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
    sample = p.sample_fitted_tree_plan(prior, rng=rng)
    assert sample.plan == replace(
        prior.base, family=family, max_samples=fraction, max_features=features
    )
    assert snapshot_generator(rng) == snapshot_generator(oracle)
    assert p.sampled_fitted_plan_from_dict(json.loads(json.dumps(asdict(sample)))) == sample
    assert p.fitted_parameter_prior_from_dict(json.loads(json.dumps(asdict(prior)))) == prior


@pytest.mark.parametrize("field", ["max_samples", "max_features"])
@pytest.mark.parametrize("kind", ["uniform", "log-uniform"])
def test_degenerate_continuous_interval_is_fraction_not_integer_count(field: str, kind: str):
    prior = p.ForestSamplingParameterPrior(
        laws=((field, p.FittedParameterLaw(kind=kind, low=1, high=1)),)
    )
    sample = p.sample_fitted_tree_plan(prior, rng=np.random.default_rng(3))
    assert getattr(sample.plan, field) == 1.0
    assert type(getattr(sample.plan, field)) is float


def test_bootstrap_category_oracle_and_all_sentinels():
    prior = p.ForestSamplingParameterPrior(
        laws=(
            (
                "bootstrap",
                p.FittedParameterLaw(
                    kind="categorical", values=("off", "on"), probabilities=(0.3, 0.7)
                ),
            ),
            ("max_samples", p.FittedParameterLaw(values=("all",))),
            (
                "max_features",
                p.FittedParameterLaw(kind="categorical", values=("all", "sqrt", "log2")),
            ),
        )
    )
    for seed in range(8):
        oracle = np.random.default_rng(seed)
        bootstrap = bool(oracle.choice(2, p=(0.3, 0.7)))
        features = (None, "sqrt", "log2")[int(oracle.integers(3))]
        sample = p.sample_fitted_tree_plan(prior, rng=np.random.default_rng(seed))
        assert isinstance(sample.plan, p.ForestSamplingPlan)
        assert sample.plan.bootstrap == bootstrap
        assert sample.plan.max_samples is None
        assert sample.plan.max_features == features


@pytest.mark.parametrize(
    "laws",
    [
        (
            ("bootstrap", p.FittedParameterLaw(values=("off",))),
            ("max_samples", p.FittedParameterLaw(values=(0.5,))),
        ),
        (("max_samples", p.FittedParameterLaw(kind="uniform", low=1, high=4)),),
        (("max_features", p.FittedParameterLaw(kind="categorical", values=(1, 5))),),
        (
            ("rows", p.FittedParameterLaw(kind="integer-uniform", low=32, high=64)),
            ("max_samples", p.FittedParameterLaw(kind="integer-uniform", low=16, high=48)),
        ),
        (("bootstrap", p.FittedParameterLaw(kind="integer-uniform", low=0, high=1)),),
    ],
)
def test_full_support_is_admitted_before_sampling(
    laws: tuple[tuple[str, p.FittedParameterLaw], ...],
):
    with pytest.raises(ValueError, match="bootstrap|fractions|max_features|max_samples"):
        p.ForestSamplingParameterPrior(base=p.ForestSamplingPlan(input_width=4), laws=laws)


def test_metadata_budget_rejects_before_parameter_rng_changes():
    prior = p.ForestSamplingParameterPrior(
        laws=(("max_features", p.FittedParameterLaw(kind="uniform", low=0.2, high=0.8)),),
        raw_limits=p.RawDrawLimits(numbers=1, draws=1, working_bytes=1),
    )
    rng = np.random.default_rng(5)
    before = snapshot_generator(rng)
    with pytest.raises(ValueError, match="budget"):
        p.sample_fitted_tree_plan(prior, rng=rng)
    assert snapshot_generator(rng) == before


def test_sampled_forest_cli_archive_and_resume(tmp_path: Path):
    request = g.request_from_dict(
        json.loads(Path("configs/generation/sampled-forest-resampling-cpu.json").read_text())
    )
    run = g.run_guarded(request, tmp_path)
    assert run.returncode == 0, run.stderr
    saved = [t for archive in tmp_path.rglob("data-*.zip") for t in g.load_group(archive)]
    assert len(saved) == 4
    records = [json.loads(t.recipe_json) for t in saved]
    assert len({r["construction_sampling"]["derived_seed"] for r in records}) == 4
    assert len({json.dumps(r["recipe"]["parameter_samples"], sort_keys=True) for r in records}) == 4
    assert (
        len(
            {
                json.dumps(r["recipe"]["fits"][0]["realization"]["function"], sort_keys=True)
                for r in records
            }
        )
        == 4
    )
    assert all("forest-sampling-parameter-prior-r0-v1" in t.recipe_json for t in saved)
    repeat = g.run_guarded(request, tmp_path)
    assert repeat.returncode == 0, repeat.stderr
    assert repeat.summary is not None
    assert repeat.summary["generated"] == 0


def test_nine_draw_receipt_roundtrip_and_parameter_tamper():
    choice = p.FittedParameterLaw
    prior = p.ForestSamplingParameterPrior(
        base=p.ForestSamplingPlan(task="classification", input_width=4),
        laws=(
            ("family", choice(kind="categorical", values=("rf", "extra_trees"))),
            ("depth", choice(kind="integer-uniform", low=1, high=3)),
            ("estimators", choice(kind="integer-uniform", low=2, high=4)),
            ("rows", choice(kind="integer-uniform", low=32, high=64)),
            ("classes", choice(kind="integer-uniform", low=2, high=5)),
            (
                "classification_rule",
                choice(kind="categorical", values=("probability_mean", "majority")),
            ),
            ("bootstrap", choice(kind="categorical", values=("on",))),
            ("max_samples", choice(kind="integer-uniform", low=8, high=16)),
            ("max_features", choice(kind="categorical", values=(1, "sqrt", "all"))),
        ),
    )
    sample = p.sample_fitted_tree_plan(prior, rng=np.random.default_rng(5))
    assert len(sample.raw) == 9
    data = json.loads(json.dumps(asdict(sample)))
    assert p.sampled_fitted_plan_from_dict(data) == sample
    data["plan"]["max_features"] = 2
    with pytest.raises(ValueError, match="raw custody replay"):
        p.sampled_fitted_plan_from_dict(data)


@pytest.mark.parametrize("field", ["max_samples", "max_features"])
@pytest.mark.parametrize(
    "kind",
    [
        "fixed",
        "categorical",
        "integer-uniform",
        "integer-uniform-exclusive",
        "uniform",
        "log-uniform",
        "capped-exponential",
    ],
)
def test_all_size_laws_match_independent_scalar_draws(field: str, kind: str):
    laws = {
        "fixed": p.FittedParameterLaw(values=(0.5,)),
        "categorical": p.FittedParameterLaw(kind="categorical", values=(1, 0.5, "all")),
        "integer-uniform": p.FittedParameterLaw(kind="integer-uniform", low=1, high=4),
        "integer-uniform-exclusive": p.FittedParameterLaw(
            kind="integer-uniform-exclusive", low=1, high=5
        ),
        "uniform": p.FittedParameterLaw(kind="uniform", low=0.25, high=1.0),
        "log-uniform": p.FittedParameterLaw(kind="log-uniform", low=0.25, high=1.0),
        "capped-exponential": p.FittedParameterLaw(
            kind="capped-exponential", rate=0.5, offset=1, cap=4
        ),
    }
    reference = np.random.default_rng(9)
    expected: int | float | None
    if kind == "fixed":
        expected = 0.5
    elif kind == "categorical":
        expected = (1, 0.5, None)[int(reference.integers(3))]
    elif kind.startswith("integer"):
        expected = 1 + int(reference.integers(4))
    elif kind == "capped-exponential":
        expected = min(4, 1 + math.floor(float(reference.exponential(2.0))))
    elif kind == "log-uniform":
        expected = math.exp(float(reference.uniform(math.log(0.25), 0.0)))
    else:
        expected = float(reference.uniform(0.25, 1.0))
    prior = p.ForestSamplingParameterPrior(
        base=p.ForestSamplingPlan(input_width=4), laws=((field, laws[kind]),)
    )
    rng = np.random.default_rng(9)
    sample = p.sample_fitted_tree_plan(prior, rng=rng)
    assert getattr(sample.plan, field) == expected
    assert type(getattr(sample.plan, field)) is type(expected)
    assert snapshot_generator(rng) == snapshot_generator(reference)


def test_per_task_fitted_freshness_requires_fit_on_readout_path():
    from r0.modules.generation.lib.task_construction import task_construction_is_fresh

    raw = json.loads(Path("configs/generation/sampled-forest-resampling-cpu.json").read_text())
    construction = g.GraphConstruction(**raw["construction"])
    assert task_construction_is_fresh(construction, limits=p.CausalLimits())
    controls = json.loads(construction.controls_json)
    skeleton = controls["source"]["skeleton"]
    skeleton["nodes"].append(skeleton["nodes"][1])
    skeleton["target"] = [[2, 0]]
    unrelated = g.GraphConstruction(json.dumps(controls), construction.seed)
    assert not task_construction_is_fresh(unrelated, limits=p.CausalLimits())
