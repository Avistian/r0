"""Explicit catalog Dirichlet laws preserve polynomial defaults and shared custody."""

import copy
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from r0.modules import priors as p


def policy():
    return p.DirichletCatalogPolicy(3.0, 5.0).encode()


def test_shared_gamma_catalog_weights_and_independent_choice_uniforms():
    rng = np.random.default_rng(42)
    oracle = np.random.default_rng(42)
    sampler = p.CategoricalSampler(rng, policy=policy())
    request = p.CategoricalParameter("random_function_fct_type", ("a", "b", "c"))
    gamma = oracle.gamma(1.0, size=3)
    expected = gamma / gamma.sum()
    draws = [sampler.categorical(request) for _ in range(4)]
    units = oracle.random(4)
    record = sampler.freeze()
    assert len(record.preferences) == 1
    assert record.version == "categorical-preferences-v2"
    weights = record.preferences[0].weights
    assert weights is not None
    np.testing.assert_array_equal(weights.draws, gamma)
    np.testing.assert_allclose(record.preferences[0].probabilities, expected, rtol=1e-15)
    assert [d.index for d in draws] == list(
        np.searchsorted(np.cumsum(expected), units, side="right")
    )
    assert rng.bit_generator.state == oracle.bit_generator.state
    assert p.categorical_preferences_from_dict(asdict(record)) == record
    continued = p.CategoricalSampler.from_preferences(record, rng)
    assert continued.categorical(request).preference == 0


def test_converter_scope_has_separate_weights_and_unrelated_preferences_stay_polynomial():
    sampler = p.CategoricalSampler(np.random.default_rng(1), policy=policy())
    for name in ("cat_mode", "random_function_fct_type", "unrelated"):
        sampler.categorical(p.CategoricalParameter(name, ("a", "b")))
    records = sampler.freeze().preferences
    first, second, unrelated = (entry.weights for entry in records)
    assert first is not None
    assert second is not None
    assert unrelated is not None
    assert asdict(first)["concentration"] == 5.0
    assert asdict(second)["concentration"] == 3.0
    assert unrelated.version == "polynomial-weight-vector-v1"


def test_bad_policy_admission_and_underflow_leave_rng_unchanged():
    with pytest.raises(ValueError, match="concentration"):
        p.DirichletCatalogPolicy(0.0, 1.0)
    with pytest.raises(ValueError, match="meta"):
        p.CategoricalSampler(np.random.default_rng(1), default_mode="local", policy=policy())
    rng = np.random.default_rng(1)
    before = copy.deepcopy(rng.bit_generator.state)
    sampler = p.CategoricalSampler(
        rng, policy=policy(), limits=p.PreferenceLimits(max_parameters=1)
    )
    with pytest.raises(ValueError, match="limit"):
        sampler.categorical(p.CategoricalParameter("cat_mode", ("a", "b")))
    assert rng.bit_generator.state == before
    tiny = p.DirichletCatalogPolicy(1e-300, 1e-300).encode()
    sampler = p.CategoricalSampler(rng, policy=tiny)
    with pytest.raises(ValueError, match="Gamma"):
        sampler.categorical(p.CategoricalParameter("cat_mode", ("a", "b")))
    assert rng.bit_generator.state == before


def test_policy_and_weight_type_cannot_be_substituted_on_replay():
    sampler = p.CategoricalSampler(np.random.default_rng(2), policy=policy())
    sampler.categorical(p.CategoricalParameter("cat_mode", ("a", "b")))
    record = sampler.freeze()
    with pytest.raises(ValueError, match="version"):
        replace(record, policy="shared")
    raw = asdict(record)
    raw["preferences"][0]["weights"]["concentration"] = 6.0
    with pytest.raises(ValueError, match="concentration"):
        p.categorical_preferences_from_dict(raw)


def converted_request():
    functions = p.JointFunctionPrior(
        functions="lin,quad", matrix=p.JointMatrixPrior(families=("gaussian",))
    )
    return p.ConvertedGraphRequest(
        p.AttachmentGraphPrior(nodes=3),
        (("a", "b"), ("c", "d")),
        rows=16,
        context_rows=8,
        calibration_rows=8,
        width_prior=p.JointWidthPrior(low=1, high=2),
        function_prior=functions,
        root_prior=p.JointRootPrior(families=("gaussian",), function=functions),
        converter_prior=p.CategoricalConverterPrior(
            modes=("neighbor_id", "softmax_id"),
            function=functions,
            embeddings=p.JointRootPrior(families=("gaussian",), function=functions),
        ),
        pipeline_prior=p.JointPipelinePrior(
            channel_importance=False,
            l2_normalization=False,
            converter=p.JointNumericalConverterPrior(
                allow_kumaraswamy=False, allow_activation=False
            ),
        ),
        categorical_policy=policy(),
    )


def test_converted_graph_owns_both_catalogs_and_replays():
    graph = p.sample_converted_graph(
        converted_request(),
        **{
            name: np.random.default_rng(i)
            for i, name in enumerate(("named_rng", "raw_rng", "calibration_rng", "fit_rng"))
        },
    )
    graph.validate_replay()
    record = graph.registry.decisions.categorical
    named = {v.request.name: v for v in record.preferences}
    for name in ("random_function_fct_type", "cat_mode"):
        weights = named[name].weights
        assert weights is not None
        assert weights.version == "dirichlet-catalog-weights-v1"
    assert len([d for d in record.draws if d.request.name == "cat_mode"]) == 2
    assert p.recipe_from_dict(asdict(graph)) == graph
    altered = asdict(graph)
    for preference in altered["registry"]["decisions"]["categorical"]["preferences"]:
        if preference["request"]["name"] == "cat_mode":
            preference["weights"]["draws"] = tuple(2 * x for x in preference["weights"]["draws"])
    # Scaling all Gamma masses preserves every conditional CDF, but changes the original draw.
    with pytest.raises(ValueError, match="replay|construction|sample"):
        p.recipe_from_dict(altered)


def test_fresh_public_saved_online_resume_has_distinct_table_preferences(tmp_path: Path):
    import json

    import torch

    from r0.modules import generation as g

    source = converted_request()
    construction = g.per_task_construction(
        g.GraphConstruction(
            json.dumps({"topology": "sampled-converted", "request": asdict(source)}), 13
        )
    )
    run = g.RunRequest(
        source.task(),
        seed=7,
        count=2,
        group_size=2,
        max_seconds=120,
        max_bytes=32_000_000,
        construction=construction,
    )
    assert g.request_from_dict(asdict(run)) == run
    result = g.run_generation(run, tmp_path)
    assert result.completed == 2
    assert result.failed == 0
    saved = list(g.load_group(next(tmp_path.rglob("data-*.zip"))))
    masses: list[dict[str, list[float]]] = []
    functions: list[list[dict[str, Any]]] = []
    with g.OnlineDatasetStream(run) as stream:
        for task in saved:
            item = next(stream)
            assert torch.equal(task.inputs, item.task.inputs)
            assert torch.equal(task.targets, item.task.targets)
            assert task.recipe_json == item.task.recipe_json
            record = json.loads(task.recipe_json)["recipe"]
            weights = record["registry"]["decisions"]["categorical"]["preferences"]
            masses.append(
                {
                    v["request"]["name"]: v["weights"]["draws"]
                    for v in weights
                    if v["request"]["name"] in ("cat_mode", "random_function_fct_type")
                }
            )
            functions.append([v["equation"]["function"] for v in record["recipe"]["nodes"]])
            stream.acknowledge(item.task_id, used_for_training=False)
    assert masses[0]["cat_mode"] != masses[1]["cat_mode"]
    assert masses[0]["random_function_fct_type"] != masses[1]["random_function_fct_type"]
    assert functions[0] != functions[1]
    assert g.run_generation(run, tmp_path).attempted == 0
