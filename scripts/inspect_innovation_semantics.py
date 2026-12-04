"""Bounded independent arithmetic and Gaussian-moment witnesses; no model training."""

import argparse
import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from r0.modules import generation as g
from r0.modules import priors as p


def refused(action: Callable[[], object], phrase: str) -> str:
    try:
        action()
    except ValueError as error:
        if phrase not in str(error):
            raise AssertionError("unexpected refusal") from error
        return str(error)
    raise AssertionError("unsupported request was accepted")


def task(rows: int = 16) -> p.LinearRecipe:
    return p.LinearRecipe(
        rows=rows,
        context_rows=rows // 2,
        features=1,
        signal_features=1,
        active_features=1,
        noise_ratio=0.0,
    )


def source(*, pinned: bool = False, vector: bool = False) -> p.NetworkRecipe:
    first = p.NetworkAffine(
        ((2.0,), (-1.0,)) if vector else ((2.0,),),
        (0.3, -0.4) if vector else (0.3,),
        activation=p.CausalActivation() if pinned or vector else p.CausalActivation("tanh"),
        placement="before" if pinned else "after",
    )
    second = p.NetworkAffine(
        ((0.5, -1.5),) if vector else ((3.0,),),
        (-0.2,),
        activation=p.CausalActivation() if vector else p.CausalActivation("tanh"),
        placement="before" if pinned else "after",
    )
    return p.NetworkRecipe(
        task(),
        p.FrozenNetworkFunction(
            1, (p.NetworkBlock((0,), (first,)), p.NetworkBlock((1,), (second,)))
        ),
    )


def placement(out: Path, profile: str) -> dict[str, Any]:
    pinned = profile != "p1-paper-placement"
    stages = (
        (None, p.NetworkInnovationStage((0.0,), (0.4,)))
        if pinned
        else (
            p.NetworkInnovationStage((0.1,), (0.4,), "pre-activation"),
            p.NetworkInnovationStage((-0.2,), (0.3,), "pre-activation"),
        )
    )
    recipe = p.with_network_innovations(
        source(pinned=pinned), p.NetworkInnovationPlan(stages, profile=profile)
    )
    noise_nodes = [i for i, node in enumerate(recipe.nodes) if node.noise_scale]
    x = np.array([[-0.8], [0.2], [1.1]])
    z0 = np.array([[0.2], [1.3], [-1.0]])
    z1 = np.array([[-0.2], [0.6], [1.1]])

    def oracle(inputs: np.ndarray, noises: list[np.ndarray]) -> np.ndarray:
        a = 2 * inputs + 0.3
        if pinned:
            return 3 * np.tanh(a) - 0.2 + 0.4 * noises[0]
        h = np.tanh(a + 0.1 + 0.4 * noises[0])
        return np.tanh(3 * h - 0.4 + 0.3 * noises[1])

    noises = [z1] if pinned else [z0, z1]
    supplied = {node: torch.tensor(z) for node, z in zip(noise_nodes, noises, strict=True)}
    expected = oracle(x, noises)
    actual = p.evaluate_network_innovation_reference(recipe, torch.tensor(x), innovations=supplied)
    np.testing.assert_allclose(actual.numpy(), expected, rtol=1e-12, atol=1e-12)
    wrong = (
        3 * np.tanh(2 * x + 0.3 + 0.4 * z1) - 0.2
        if pinned
        else np.tanh(3 * (np.tanh(2 * x + 0.3) + 0.1 + 0.4 * z0) - 0.2) - 0.2 + 0.3 * z1
    )
    assert np.max(np.abs(wrong - expected)) > 0.05
    invalid = dict(supplied)
    invalid[noise_nodes[0]] = torch.full_like(invalid[noise_nodes[0]], float("nan"))
    refusal = refused(
        lambda: p.evaluate_network_innovation_reference(
            recipe, torch.tensor(x), innovations=invalid
        ),
        "fixed innovations",
    )
    generated = p.generate_task(recipe, seed=17, task_id=3)
    errors: list[float] = []
    for row in (0, 7, 15):
        original = p.network_innovation_row(recipe, seed=17, task_id=3, row=row)
        wanted = oracle(
            generated.inputs[row : row + 1].numpy(), [original[n].numpy() for n in noise_nodes]
        )
        errors.append(float(np.max(np.abs(wanted - generated.scores[row : row + 1].numpy()))))
        np.testing.assert_allclose(
            generated.targets[row : row + 1].numpy(), wanted[:, 0], rtol=1e-12, atol=1e-12
        )
    archive = out / (profile + ".zip")
    g.save_group(archive, [(3, generated)], max_bytes=2_000_000)
    restored = next(g.load_group(archive))
    assert restored.recipe_json == generated.recipe_json
    assert torch.equal(restored.targets, generated.targets)
    decoded = p.recipe_from_dict(json.loads(restored.recipe_json)["recipe"])
    assert decoded == recipe
    return {
        "profile": profile,
        "compiled_noise_nodes": noise_nodes,
        "literal_inputs": x[:, 0].tolist(),
        "innovations": [z[:, 0].tolist() for z in noises],
        "expected_outputs": expected[:, 0].tolist(),
        "max_fixed_response_error": float(np.max(np.abs(actual.numpy() - expected))),
        "max_generated_row_error": max(errors),
        "wrong_placement_max_error": float(np.max(np.abs(wrong - expected))),
        "archive_replay": True,
        "nonfinite_refusal": refusal,
    }


def scopes() -> list[dict[str, Any]]:
    reports: list[dict[str, Any]] = []
    for scope in ("shared", "per-block", "per-channel"):
        rng = np.random.default_rng(31)
        expected = np.random.default_rng(31)
        if scope == "shared":
            s, m = expected.uniform(0.1, 0.5), expected.uniform(-0.2, 0.2)
            scales, means = [(s, s), (s,)], [(m, m), (m,)]
        elif scope == "per-block":
            s0, m0 = expected.uniform(0.1, 0.5), expected.uniform(-0.2, 0.2)
            s1, m1 = expected.uniform(0.1, 0.5), expected.uniform(-0.2, 0.2)
            scales, means = [(s0, s0), (s1,)], [(m0, m0), (m1,)]
        else:
            s0, m0 = expected.uniform(0.1, 0.5, 2), expected.uniform(-0.2, 0.2, 2)
            s1, m1 = expected.uniform(0.1, 0.5), expected.uniform(-0.2, 0.2)
            scales, means = [tuple(s0), (s1,)], [tuple(m0), (m1,)]
        recipe = p.sample_network_innovations(
            source(vector=True),
            p.NetworkInnovationRequest(
                p.NetworkScalarPrior("uniform", 0.1, 0.5),
                mean=p.NetworkScalarPrior("uniform", -0.2, 0.2),
                scale_scope=scope,
                mean_scope=scope,
            ),
            statistics_rng=rng,
        )
        assert recipe.plan is not None
        assert recipe.sampling is not None
        assert recipe.source is not None
        for stage, scale, mean in zip(recipe.plan.stages, scales, means, strict=True):
            assert stage is not None
            np.testing.assert_allclose(stage.scales, scale, rtol=1e-14, atol=1e-14)
            np.testing.assert_allclose(stage.means, mean, rtol=1e-14, atol=1e-14)
        np.testing.assert_equal(rng.bit_generator.state, expected.bit_generator.state)
        recipe.sampling.validate_replay(recipe.source)
        x = np.array([[-0.8], [0.2], [1.1]])
        z0 = np.array([[0.2, -0.7], [1.3, 0.4], [-1.0, 0.5]])
        z1 = np.array([[-0.2], [0.6], [1.1]])
        hidden = x @ np.array([[2.0, -1.0]]) + [0.3, -0.4] + means[0] + np.array(scales[0]) * z0
        wanted = hidden @ np.array([[0.5], [-1.5]]) - 0.2 + means[1] + np.array(scales[1]) * z1
        nodes = [i for i, node in enumerate(recipe.nodes) if node.noise_scale]
        actual = p.evaluate_network_innovation_reference(
            recipe,
            torch.tensor(x),
            innovations={nodes[0]: torch.tensor(z0), nodes[1]: torch.tensor(z1)},
        )
        np.testing.assert_allclose(actual.numpy(), wanted, rtol=1e-12, atol=1e-12)
        reports.append(
            {
                "scope": scope,
                "expected_scales": scales,
                "expected_means": means,
                "scalar_records": len(recipe.sampling.parameters),
                "rng_exact": True,
                "runtime_max_error": float(np.max(np.abs(actual.numpy() - wanted))),
            }
        )
    rng = np.random.default_rng(31)
    expected = 0.4 * abs(np.random.default_rng(31).normal())
    recipe = p.sample_network_innovations(
        source(pinned=True),
        p.network_source_innovations(
            source="p1-778f0d0",
            scale=p.NetworkScalarPrior("fixed", 0.4, 0.4),
            pre_sample_scales=True,
        ),
        statistics_rng=rng,
    )
    assert recipe.plan is not None
    assert recipe.plan.stages[0] is None
    assert recipe.plan.stages[1] is not None
    assert np.isclose(recipe.plan.stages[1].scales[0], expected, rtol=1e-14, atol=1e-14)
    reports.append(
        {"scope": "pinned-half-normal", "expected_scale": expected, "first_affine_exempt": True}
    )
    return reports


def causal(out: Path) -> dict[str, Any]:
    n = 8192
    recipe = p.FunctionalCausalRecipe(
        task(n),
        (
            p.FunctionalCausalNode(
                (), p.FrozenLinearFunction(((1.0,),)), root=p.JointRootBase("gaussian", 1)
            ),
            p.FunctionalCausalNode((0,), p.FrozenLinearFunction(((2.0,),)), noise_scale=(0.4,)),
            p.FunctionalCausalNode(
                (0, 1), p.FrozenLinearFunction(((0.2, -1.5),)), noise_scale=(0.7,)
            ),
        ),
        ((0, 0),),
        ((2, 0),),
    )
    base = p.generate_task(recipe, seed=17, task_id=3)
    hidden = p.generate_task(replace(recipe, observed=((1, 0),)), seed=17, task_id=3)
    assert torch.equal(base.targets, hidden.targets)
    x, h, y = base.inputs[:, 0].numpy(), hidden.inputs[:, 0].numpy(), base.targets.numpy()
    residual = y - (-2.8 * x)
    hidden_noise = h - 2 * x
    target_noise = y - (0.2 * x - 1.5 * h)
    for noise, variance in ((hidden_noise, 0.16), (target_noise, 0.49)):
        assert abs(noise.mean()) < 6 * np.sqrt(variance / n)
        assert abs(noise.var(ddof=1) - variance) < 6 * variance * np.sqrt(2 / (n - 1))
    covariance = float(np.cov(hidden_noise, target_noise)[0, 1])
    assert abs(covariance) < 6 * np.sqrt(0.16 * 0.49 / n)
    expected_variance = 0.85
    mean_tolerance = 6 * np.sqrt(expected_variance / n)
    variance_tolerance = 6 * expected_variance * np.sqrt(2 / (n - 1))
    assert abs(residual.mean()) < mean_tolerance
    assert abs(residual.var(ddof=1) - expected_variance) < variance_tolerance
    assert abs(residual.var(ddof=1) - 0.49) > variance_tolerance
    cut = p.HardIntervention(1, (0,), (0.75,))
    pair = p.generate_causal_pair(recipe, interventions=(cut,), seed=17, task_id=3)
    np.testing.assert_allclose(
        pair.after.targets.numpy() - y, -1.5 * (0.75 - h), rtol=1e-12, atol=1e-12
    )
    assert torch.equal(pair.before.inputs, pair.after.inputs)
    readout_pair = p.generate_causal_pair(
        replace(recipe, observed=((1, 0),)),
        interventions=(replace(cut, location="readout"),),
        seed=17,
        task_id=3,
    )
    assert torch.equal(readout_pair.before.targets, readout_pair.after.targets)
    assert torch.all(readout_pair.after.inputs == 0.75)
    population = p.generate_causal_pair(
        recipe, interventions=(cut,), mode="population", population=2, seed=17, task_id=3
    )
    fresh_residual = population.after.targets.numpy() - (
        0.2 * population.after.inputs[:, 0].numpy() - 1.125
    )
    assert abs(fresh_residual.mean()) < 6 * np.sqrt(0.49 / n)
    assert abs(fresh_residual.var(ddof=1) - 0.49) < 6 * 0.49 * np.sqrt(2 / (n - 1))
    assert not torch.equal(pair.after.targets, population.after.targets)
    pair_path = out / "matched-pair"
    g.save_causal_pair(pair_path, pair, max_bytes=8_000_000)
    loaded_pair = g.load_causal_pair(pair_path)
    assert torch.equal(loaded_pair.after.targets, pair.after.targets)
    archive = out / "linear-scm.zip"
    g.save_group(archive, [(3, base)], max_bytes=8_000_000)
    reopened = next(g.load_group(archive))
    assert torch.equal(reopened.targets, base.targets)
    return {
        "rows": n,
        "conditional_mean": "-2.8*x",
        "conditional_variance": 0.85,
        "hidden_noise_variance": float(hidden_noise.var(ddof=1)),
        "target_noise_variance": float(target_noise.var(ddof=1)),
        "innovation_covariance": covariance,
        "sample_residual_mean": float(residual.mean()),
        "sample_residual_variance": float(residual.var(ddof=1)),
        "mean_tolerance": float(mean_tolerance),
        "variance_tolerance": float(variance_tolerance),
        "matched_cut_max_error": float(
            np.max(np.abs(pair.after.targets.numpy() - y + 1.5 * (0.75 - h)))
        ),
        "readout_only_target_unchanged": True,
        "matched_pair_archive": True,
        "fresh_cut_variance": float(fresh_residual.var(ddof=1)),
        "fresh_cut_expected_variance": 0.49,
        "archive_replay": True,
    }


def unsupported() -> dict[str, str]:
    base = p.network_source_innovations(
        source="p1-778f0d0", scale=p.NetworkScalarPrior("fixed", 0.4, 0.4)
    )
    sampled = p.sample_network(
        p.NetworkSamplingRequest(1, (2, 1), families=("gated",)),
        named_rng=np.random.default_rng(7),
        raw_rng=np.random.default_rng(42),
    )
    gated = p.NetworkRecipe(task(), sampled)
    plan = p.NetworkInnovationPlan(
        (None, p.NetworkInnovationStage((0.0,), (0.4,))), profile="p1-778f0d0-placement"
    )
    return {
        "undisclosed_paper_mean": refused(
            lambda: p.network_source_innovations(source="p1-paper"), "undisclosed"
        ),
        "pinned_per_channel_base": refused(
            lambda: replace(base, scale_scope="per-channel"), "shared base scale"
        ),
        "source_gated_blocks": refused(
            lambda: p.with_network_innovations(gated, plan), "single-expert"
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=False)
    report = {
        "generator_source_base": "4a5083c",
        "numpy": np.__version__,
        "torch": str(torch.__version__),
        "placements": [
            placement(out, profile)
            for profile in (
                "p1-paper-placement",
                "p1-778f0d0-placement",
                "tabicl-9530bd6-placement",
            )
        ],
        "statistics": scopes(),
        "unsupported": unsupported(),
        "linear_scm": causal(out),
        "qualification": "bounded author-executed independent oracle; not full-source acceptance",
    }
    (out / "receipt.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"status": "PASS", "receipt": str(out / "receipt.json")}))


if __name__ == "__main__":
    main()
