"""Frozen generic converted replay must not call any learned function materializer."""

import copy
import json
from dataclasses import asdict
from typing import Any

import numpy as np
import pytest
import torch

from r0.modules import priors as p


def graph(mode: str = "neighbor_func"):
    function = p.JointFunctionPrior(functions="disc", discretization_centers=2)
    request = p.ConvertedGraphRequest(
        p.CauchyGraphPrior(2, 1e100),
        (("a", "b", "c"), ()),
        ("no", "yes"),
        rows=16,
        context_rows=8,
        calibration_rows=16,
        subsample=False,
        width_prior=p.JointWidthPrior(1, 2),
        function_prior=function,
        root_prior=p.JointRootPrior(families=("gaussian",), function=function),
        converter_prior=p.CategoricalConverterPrior(
            modes=(mode,),
            function=function,
            embeddings=p.JointRootPrior(families=("gaussian",), function=function),
        ),
    )
    streams = [np.random.default_rng(s) for s in (8, 2, 5, 6)]
    return p.sample_converted_graph(
        request,
        named_rng=streams[0],
        raw_rng=streams[1],
        calibration_rng=streams[2],
        fit_rng=streams[3],
    )


@pytest.mark.parametrize("mode", ["neighbor_func", "softmax_disc", "softmax_int"])
def test_frozen_custody_emits_identical_tasks_without_refitting(
    mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from r0.modules.priors.lib import (
        categorical_converter_realization,
        converted_graph_materialization,
    )

    sampled = graph(mode)
    expected = p.generate_task(sampled, seed=19, task_id=23)

    def fail(*args: object, **kwargs: object) -> Any:
        raise AssertionError("frozen replay called a materializer")

    monkeypatch.setattr(converted_graph_materialization, "materialize_joint_function", fail)
    monkeypatch.setattr(converted_graph_materialization, "materialize_joint_root", fail)
    # Converter embeddings/post-functions must use the same frozen resolver.
    monkeypatch.setattr(categorical_converter_realization, "materialize_joint_function", fail)
    monkeypatch.setattr(categorical_converter_realization, "materialize_joint_root", fail)
    restored = p.converted_graph_from_dict_frozen(json.loads(json.dumps(asdict(sampled))))
    assert restored == sampled
    actual = p.generate_frozen_converted(restored, seed=19, task_id=23)
    assert actual.recipe_json == expected.recipe_json
    assert actual.mechanism_json == expected.mechanism_json
    assert actual.source_task_id == expected.source_task_id
    for name in (
        "inputs",
        "targets",
        "scores",
        "probabilities",
        "context_indices",
        "query_indices",
    ):
        assert torch.equal(getattr(actual, name), getattr(expected, name))


def test_frozen_rejects_raw_draw_and_final_stream_tampering() -> None:
    sampled = graph()
    document = json.loads(json.dumps(asdict(sampled)))
    changed = copy.deepcopy(document)
    changed["final"][0] = changed["initial"][0]
    with pytest.raises(ValueError, match="construction differs"):
        p.converted_graph_from_dict_frozen(changed)
    changed = copy.deepcopy(document)
    changed["raw"][0]["role"] += "-tampered"
    with pytest.raises(ValueError, match="raw|binding|draw"):
        p.converted_graph_from_dict_frozen(changed)
