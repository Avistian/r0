"""Independent NumPy arithmetic witness for the opt-in original PFN initializer."""

import argparse
import copy
import hashlib
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from r0.modules import generation as g
from r0.modules import priors as p

LITERAL_INPUTS = ((-2.0, 0.0, 1.0), (0.0, 0.0, 0.0), (1.0, -1.0, 2.0), (3.0, 1.0, -2.0))


def reference(engine: str, dropout: float) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rng = np.random.Generator(getattr(np.random, engine)(42))
    layers: list[dict[str, Any]] = []
    incoming = 3
    for index, width in enumerate((8, 5, 1)):
        raw_weight = rng.normal(size=(width, incoming))
        uniform = rng.random((width, incoming))
        rate = 0.0 if index == 0 else dropout
        weights = raw_weight * (uniform >= rate) * (0.4 / (1 - rate))
        raw_bias = rng.normal(size=width) * (0.4 / (1 - dropout))
        bias = raw_bias * (rng.random(width) >= dropout)
        layers.append({"weight": weights, "bias": bias, "unmasked_bias": raw_bias})
        incoming = width
    return layers, dict(rng.bit_generator.state)


def forward(layers: list[dict[str, Any]], x: np.ndarray, activation: str, *, wrong: bool = False):
    state = x.copy()
    for index, layer in enumerate(layers):
        state = state @ layer["weight"].T + layer["unmasked_bias" if wrong else "bias"]
        if index != len(layers) - 1:
            state = np.tanh(state) if activation == "tanh" else np.maximum(state, 0)
    return state


def witness(out: Path, engine: str, dropout: float, activation: str) -> dict[str, Any]:
    request = p.NetworkSamplingRequest(
        3,
        (8, 5, 1),
        families=("individual-sparse",),
        mask_profile="pfn-original-individual",
        weight_scale=0.4,
        bias_scale=0,
        dropout=dropout,
        fan_in=False,
        scale_exponent=1,
        activations=(p.CausalActivation(activation),),
        placement="after",
        output_activation=False,
    )
    raw = np.random.Generator(getattr(np.random, engine)(42))
    sampled = p.sample_network(request, named_rng=np.random.default_rng(7), raw_rng=raw)
    layers, expected_state = reference(engine, dropout)
    np.testing.assert_equal(raw.bit_generator.state, expected_state)
    x = np.array(LITERAL_INPUTS)
    expected = forward(layers, x, activation)
    actual = p.evaluate_frozen_function(sampled.function, torch.tensor(x)).numpy()
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
    counterfactual = float(np.max(np.abs(forward(layers, x, activation, wrong=True) - expected)))
    sampled.validate_replay()
    recipe = p.NetworkRecipe(
        p.LinearRecipe(
            rows=16,
            context_rows=8,
            features=3,
            signal_features=3,
            active_features=3,
            noise_ratio=0.0,
        ),
        sampled,
    )
    task = p.generate_task(recipe, seed=7, task_id=11)
    expected_scores = forward(layers, task.inputs.numpy(), activation)
    np.testing.assert_allclose(task.scores.numpy(), expected_scores, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(task.targets.numpy(), expected_scores[:, 0], rtol=1e-12, atol=1e-12)
    archive = out / f"{engine}-{dropout}-{activation}.zip"
    g.save_group(archive, [(11, task)], max_bytes=2_000_000)
    reopened = next(g.load_group(archive))
    assert reopened.recipe_json == task.recipe_json
    assert torch.equal(reopened.targets, task.targets)
    decoded = p.recipe_from_dict(json.loads(reopened.recipe_json)["recipe"])
    assert isinstance(decoded, p.NetworkRecipe)
    restored = p.evaluate_frozen_function(decoded.function, torch.tensor(x)).numpy()
    np.testing.assert_allclose(restored, expected, rtol=1e-12, atol=1e-12)
    bad = torch.tensor([[float("inf"), 0.0, 0.0]], dtype=torch.float64)
    try:
        p.evaluate_frozen_function(sampled.function, bad)
    except ValueError as error:
        if "finite" not in str(error):
            raise AssertionError("unexpected refusal") from error
    else:
        raise AssertionError("nonfinite input was accepted")
    return {
        "engine": engine,
        "dropout": dropout,
        "activation": activation,
        "expected_outputs": expected[:, 0].tolist(),
        "max_forward_error": float(np.max(np.abs(actual - expected))),
        "max_task_score_error": float(np.max(np.abs(task.scores.numpy() - expected_scores))),
        "wrong_unmasked_bias_max_error": counterfactual,
        "constant_task_scores": bool(np.all(expected_scores == expected_scores[0])),
        "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
        "nonfinite_input_rejected": True,
    }


def rollback() -> dict[str, Any]:
    request = p.NetworkSamplingRequest(
        3,
        (8, 5, 1),
        families=("individual-sparse",),
        mask_profile="pfn-original-individual",
        weight_scale=1e308,
        bias_scale=0,
        dropout=0.9,
        fan_in=False,
        scale_exponent=1,
    )
    streams = [np.random.default_rng(seed) for seed in (7, 42)]
    before = [copy.deepcopy(rng.bit_generator.state) for rng in streams]
    try:
        with np.errstate(over="ignore", invalid="ignore"):
            p.sample_network(request, named_rng=streams[0], raw_rng=streams[1])
    except ValueError as error:
        failure = str(error)
    else:
        raise AssertionError("nonfinite parameter construction was accepted")
    for rng, state in zip(streams, before, strict=True):
        np.testing.assert_equal(rng.bit_generator.state, state)
    try:
        replace(request, dropout=1.0)
    except ValueError as error:
        if "dropout < 1" not in str(error):
            raise AssertionError("unexpected refusal") from error
    else:
        raise AssertionError("singular dropout was accepted")
    return {
        "construction_failure": failure,
        "both_streams_restored": True,
        "singular_dropout_rejected": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=False)
    cases = [
        witness(out, engine, dropout, activation)
        for engine in ("PCG64", "Philox", "MT19937")
        for dropout in (0.2, 0.7)
        for activation in ("tanh", "relu")
    ]
    assert any(case["wrong_unmasked_bias_max_error"] > 1e-3 for case in cases)
    report = {
        "version": "pfn-initializer-numerical-witness-v1",
        "generator_source_base": "1fb9c29",
        "numpy": np.__version__,
        "torch": str(torch.__version__),
        "cpu_threads": torch.get_num_threads(),
        "seeds": {"raw": 42, "named": 7, "task": 7, "task_id": 11},
        "weight_scale": 0.4,
        "arithmetic": "float64",
        "scope": "original PFN parameter/activation assembly; zero innovations",
        "request_geometry": [3, 8, 5, 1],
        "literal_inputs": LITERAL_INPUTS,
        "cases": cases,
        "guards": rollback(),
        "full_paper_prior": "UNKNOWN",
        "learning_difficulty": "NOT_MEASURED",
    }
    (out / "receipt.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(
        json.dumps(
            {
                "cases": len(cases),
                "max_forward_error": max(row["max_forward_error"] for row in cases),
                "receipt": str(out / "receipt.json"),
            }
        )
    )


if __name__ == "__main__":
    main()
