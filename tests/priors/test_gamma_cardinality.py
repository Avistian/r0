"""Literal count laws, downstream vocabulary custody and atomic failure."""

import copy
import json
import math
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.priors.lib.construction_identity import construction_identity
from r0.modules.priors.lib.representatives import encode


@pytest.mark.parametrize("engine", ["PCG64", "PCG64DXSM", "Philox", "SFC64", "MT19937"])
@pytest.mark.parametrize("rounding", ["nearest-even", "floor", "ceil"])
def test_literal_gamma_count_law(engine: str, rounding: str) -> None:
    rng = np.random.Generator(getattr(np.random, engine)(31))
    oracle = copy.deepcopy(rng)
    prior = p.GammaCardinalityPrior(2.5, 0.7, 64, rounding)
    unit = float(oracle.gamma(2.5))
    count = {"nearest-even": round, "floor": math.floor, "ceil": math.ceil}[rounding](
        unit / 0.7
    ) + 2
    result = p.sample_gamma_cardinality(prior, rng=rng)
    assert (result.gamma_unit, result.gamma_value, result.count) == (unit, unit / 0.7, count)
    np.testing.assert_array_equal(rng.random(8), oracle.random(8))
    result.validate_replay()


def test_count_caps_do_not_clip_retry_or_advance_rng() -> None:
    rng = np.random.default_rng(31)
    before = copy.deepcopy(rng)
    with pytest.raises(ValueError, match="maximum"):
        p.sample_gamma_cardinality(p.GammaCardinalityPrior(1000.0, 0.001, 3), rng=rng)
    np.testing.assert_array_equal(rng.random(8), before.random(8))
    for invalid in (0.0, float("inf"), -1.0):
        with pytest.raises(ValueError, match="nonfinite|underflowed"):
            p.GammaCardinalityPrior(1.0, 1.0, 8).realize(invalid)
    for value in (True, 2.0, 1025):
        with pytest.raises(ValueError, match="Gamma cardinality"):
            p.GammaCardinalityPrior(1.0, 1.0, value)  # type: ignore[arg-type]


def request(mode: str = "neighbor_int", target: bool = True) -> p.GammaConvertedRequest:
    functions = p.JointFunctionPrior(
        functions="lin", matrix=p.JointMatrixPrior(families=("gaussian",))
    )
    template = p.ConvertedGraphRequest(
        p.AttachmentGraphPrior(nodes=2),
        (("a", "b"), ()),
        ("no", "yes") if target else (),
        rows=16,
        context_rows=8,
        calibration_rows=16,
        width_prior=p.JointWidthPrior(low=1, high=2),
        function_prior=functions,
        root_prior=p.JointRootPrior(families=("gaussian",), function=functions),
        converter_prior=p.CategoricalConverterPrior(
            modes=(mode,),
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
    )
    prior = p.GammaCardinalityPrior(2.0, 2.0, 8)
    return p.GammaConvertedRequest(template, (prior, None), prior if target else None)


def streams():
    return {
        name: np.random.default_rng(i)
        for i, name in enumerate(
            ("cardinality_rng", "named_rng", "raw_rng", "calibration_rng", "fit_rng")
        )
    }


@pytest.mark.parametrize("target", [False, True])
@pytest.mark.parametrize("mode", ["neighbor_int", "softmax_int"])
def test_generated_vocabulary_archive_and_trace(mode: str, target: bool, tmp_path: Path) -> None:
    graph = p.sample_gamma_converted_graph(request(mode, target), **streams())
    assert graph.graph.request.vocabularies[1] == ()
    task = p.generate_task(graph, seed=3, task_id=9)
    assert len(task.feature_schema[0].vocabulary) == graph.cardinalities[0].count
    if target:
        assert len(task.classes) == graph.cardinalities[1].count
    path = tmp_path / "gamma.zip"
    g.save_group(path, [(9, task)], max_bytes=20_000_000)
    loaded = next(g.load_group(path))
    decoded = p.recipe_from_dict(json.loads(loaded.recipe_json)["recipe"])
    assert decoded == graph
    replay = p.generate_task(decoded, seed=3, task_id=9)
    assert torch.equal(replay.inputs, loaded.inputs)
    assert torch.equal(replay.targets, loaded.targets)
    assert p.explain_generation(loaded, [15, 0, 15])["rows"] == [15, 0, 15]
    resplit = p.generate_task(
        graph.with_task(replace(graph.task, context_rows=7, split=1)), seed=3, task_id=9
    )
    assert resplit.source_task_id == task.source_task_id
    assert resplit.episode_id != task.episode_id
    assert torch.equal(resplit.inputs, task.inputs)


def test_failed_child_rolls_back_all_five_streams() -> None:
    from r0.modules.priors.lib.converted_graph_sampling import sample_converted_graph

    def fail_after_child(*args: Any, **kwargs: Any) -> None:
        sample_converted_graph(*args, **kwargs)
        raise ValueError("late failure")

    rngs = streams()
    before = copy.deepcopy(rngs)
    with (
        patch(
            "r0.modules.priors.lib.gamma_converted.sample_converted_graph",
            side_effect=fail_after_child,
        ),
        pytest.raises(ValueError, match="late failure"),
    ):
        p.sample_gamma_converted_graph(request(), **rngs)
    for key in rngs:
        np.testing.assert_array_equal(rngs[key].random(8), before[key].random(8))


def test_corrupt_counts_and_child_reject_before_restore() -> None:
    graph = p.sample_gamma_converted_graph(request(), **streams())
    for key, value in (("count", True), ("count", 8), ("gamma_value", 999.0)):
        raw = asdict(graph)
        raw["cardinalities"][0][key] = value
        with (
            patch.object(
                type(graph.initial[0]), "restore", side_effect=AssertionError("early restore")
            ),
            pytest.raises(ValueError, match="metadata"),
        ):
            p.recipe_from_dict(raw)
    raw = asdict(graph)
    raw["graph"]["request"]["vocabularies"] = (("a", "b"), ())
    with (
        patch.object(
            type(graph.initial[0]), "restore", side_effect=AssertionError("early restore")
        ),
        pytest.raises(ValueError, match="child request"),
    ):
        p.recipe_from_dict(raw)


def test_per_task_receipt_trace_and_seed_tampering() -> None:
    req = request()
    source = {"topology": "gamma-converted", "request": asdict(req)}
    receipt = construction_identity(source, construction_seed=73, episode_seed=3, task_id=9)
    rngs = [
        np.random.default_rng(s) for s in np.random.SeedSequence(receipt["derived_seed"]).spawn(5)
    ]
    graph = p.sample_gamma_converted_graph(
        req,
        cardinality_rng=rngs[0],
        named_rng=rngs[1],
        raw_rng=rngs[2],
        calibration_rng=rngs[3],
        fit_rng=rngs[4],
    )
    task = p.generate_task(graph, seed=3, task_id=9)
    raw = json.loads(task.recipe_json)
    raw["construction_sampling"] = receipt
    transported = replace(task, recipe_json=encode(raw))
    assert p.explain_generation(transported, [0, 15])["rows"] == [0, 15]
    for field in ("derived_seed", "task_id", "source_sha256"):
        forged = copy.deepcopy(raw)
        forged["construction_sampling"][field] = "bad"
        with pytest.raises(ValueError, match="receipt"):
            p.explain_generation(replace(task, recipe_json=encode(forged)), [0])


def test_request_caps_and_aliases_fail_without_rng_changes() -> None:
    req = request()
    with pytest.raises(ValueError, match="limit|budget"):
        p.GammaConvertedRequest(
            replace(req.template, limits=replace(req.template.limits, parameters=1)),
            req.feature_priors,
            req.target_prior,
        )
    rngs = streams()
    rngs["cardinality_rng"] = rngs["named_rng"]
    before = copy.deepcopy(rngs["named_rng"])
    with pytest.raises(ValueError, match="alias|distinct"):
        p.sample_gamma_converted_graph(req, **rngs)
    np.testing.assert_array_equal(rngs["named_rng"].random(8), before.random(8))


def test_snapshot_cap_precedes_rng_cloning() -> None:
    cap = p.RawDrawLimits(state_bytes=1)
    req = request()
    req = replace(req, template=replace(req.template, raw_limits=cap))
    with patch("copy.deepcopy", side_effect=AssertionError("early clone")):
        with pytest.raises(ValueError, match="byte|budget|limit"):
            p.sample_gamma_cardinality(
                p.GammaCardinalityPrior(2.0, 1.0, 8), rng=np.random.default_rng(3), raw_limits=cap
            )
        with pytest.raises(ValueError, match="byte|budget|limit"):
            p.sample_gamma_converted_graph(req, **streams())
