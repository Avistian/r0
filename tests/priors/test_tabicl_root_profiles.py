"""Independent conditional-law oracle for the distinct TabICL input profile."""

import copy
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest

from r0.modules import generation as g
from r0.modules import priors as p


@pytest.mark.parametrize("engine", ["PCG64", "PCG64DXSM", "Philox", "SFC64", "MT19937"])
def test_tabicl_mixed_oracle_and_raw_replay(engine: str):
    model = np.random.Generator(getattr(np.random, engine)(37))
    selection = np.random.Generator(getattr(np.random, engine)(811))
    m, s = copy.deepcopy(model), copy.deepcopy(selection)
    width = 64
    mu, z = m.normal(size=width), m.normal(size=width)
    zipf, categorical, normal = (0.66 * float(s.random()) for _ in range(3))
    expected: list[p.SourceRootCoordinate] = []
    for i in range(width):
        if s.random() > normal:
            expected.append(
                p.SourceRootCoordinate(
                    "gaussian", location=float(mu[i]), scale=abs(float(mu[i]) * float(z[i]))
                )
            )
        elif s.random() > categorical:
            count = int(s.integers(2, 21))
            weights = s.random(count)
            expected.append(
                p.SourceRootCoordinate(
                    "categorical", probabilities=tuple(map(float, weights / weights.sum()))
                )
            )
        elif s.random() > zipf:
            expected.append(
                p.SourceRootCoordinate("zipf", exponent=2 + 2 * float(s.random()), clip=10)
            )
        else:
            expected.append(p.SourceRootCoordinate("unit_uniform"))
    result = p.sample_source_root_profile(
        p.SourceRootProfile(width, selector="tabicl-code-mixed", presample_gaussian=True),
        model_rng=model,
        selection_rng=selection,
    )
    assert result.law.coordinates == tuple(expected)
    assert result.thresholds == (zipf, categorical, normal)
    assert result.source == "tabicl-9530bd6-law-selection"
    assert "zipf_threshold_unused" not in {r.role for r in result.raw}
    assert result.source_normalization == tuple(
        "batch-sample-standardization"
        if c.family == "categorical"
        else "batch-centering"
        if c.family == "zipf"
        else "none"
        for c in expected
    )
    np.testing.assert_equal(model.bit_generator.state, m.bit_generator.state)
    np.testing.assert_equal(selection.bit_generator.state, s.bit_generator.state)
    assert p.sampled_source_root_profile_from_dict(json.loads(json.dumps(asdict(result)))) == result
    with pytest.raises(ValueError, match="source|replay"):
        replace(result, source="tabpfn-mlp-778f0d0-law-selection")


@pytest.mark.parametrize("method", ["normal", "uniform"])
@pytest.mark.parametrize("presample", [False, True])
def test_direct_profile_presampling_and_unused_draws(method: str, presample: bool):
    model, selection = np.random.default_rng(17), np.random.default_rng(18)
    before = copy.deepcopy(selection.bit_generator.state)
    result = p.sample_source_root_profile(
        p.SourceRootProfile(3, selector=f"tabicl-code-{method}", presample_gaussian=presample),
        model_rng=model,
        selection_rng=selection,
    )
    assert before == selection.bit_generator.state
    assert len(result.model_gaussians) == (3 if presample else 0)
    assert len(result.raw) == (2 if presample else 0)
    if method == "normal" and presample:
        assert result.law.coordinates == result.model_gaussians
    else:
        assert (
            result.law.coordinates
            == (p.SourceRootCoordinate("gaussian" if method == "normal" else "unit_uniform"),) * 3
        )


def test_mixed_all_branches_and_twenty_categories_reachable():
    families: set[str] = set()
    counts: set[int] = set()
    for seed in range(20):
        result = p.sample_source_root_profile(
            p.SourceRootProfile(32, selector="tabicl-code-mixed"),
            model_rng=np.random.default_rng(1),
            selection_rng=np.random.default_rng(seed),
        )
        families.update(c.family for c in result.law.coordinates)
        counts.update(
            len(c.probabilities) for c in result.law.coordinates if c.family == "categorical"
        )
    assert families == {"gaussian", "unit_uniform", "categorical", "zipf"}
    assert 20 in counts
    assert 2 in counts


def test_tabicl_root_batch_normalization_uses_emitted_rows():
    result = p.sample_source_root_profile(
        p.SourceRootProfile(32, selector="tabicl-code-mixed"),
        model_rng=np.random.default_rng(1),
        selection_rng=np.random.default_rng(1),
    )
    modes = tuple(
        "standardize"
        if c.family == "categorical"
        else "center"
        if c.family == "zipf"
        else "identity"
        for c in result.law.coordinates
    )
    raw = p.draw_source_root(result.law, rows=128, rng=np.random.default_rng(6))
    actual, record = p.draw_source_root_batch_reference(
        result.law, modes=modes, rows=128, rng=np.random.default_rng(6)
    )
    expected = raw.copy()
    for j, mode in enumerate(modes):
        if mode != "identity":
            expected[:, j] -= raw[:, j].mean()
        if mode == "standardize":
            expected[:, j] /= raw[:, j].std(ddof=1)
    np.testing.assert_array_equal(actual, expected)
    assert record.rows == 128


def test_sampled_root_graph_archive_and_replay(tmp_path: Path):
    profile = p.sample_source_root_profile(
        p.SourceRootProfile(16, selector="tabicl-code-mixed"),
        model_rng=np.random.default_rng(1),
        selection_rng=np.random.default_rng(1),
    )
    assert any(len(c.probabilities) > 10 for c in profile.law.coordinates)
    root = p.sample_source_root_base(profile, modes=("identity",) * 16)
    decoded = p.sampled_source_root_base_from_dict(json.loads(json.dumps(asdict(root))))
    assert root == decoded
    identity = tuple(tuple(float(i == j) for j in range(16)) for i in range(16))
    graph = p.FunctionalCausalRecipe(
        p.LinearRecipe(
            rows=16, context_rows=8, features=16, signal_features=16, active_features=16
        ),
        (
            p.FunctionalCausalNode(
                (), p.FrozenLinearFunction(identity), root, version="functional-causal-node-v2"
            ),
            p.FunctionalCausalNode((0,), p.FrozenLinearFunction(((1.0,) * 16,))),
        ),
        tuple((0, j) for j in range(16)),
        ((1, 0),),
    )
    restored = p.recipe_from_dict(json.loads(json.dumps(asdict(graph))))
    task = p.generate_task(restored, seed=31, task_id=2**54 + 1)
    assert p.explain_generation(task, [15, 0, 15])["signal_max_error"] < 1e-12
    archive = tmp_path / "tabicl-root.zip"
    g.save_group(archive, [(2**54 + 1, task)], max_bytes=16 * 1024**2)
    saved = next(g.load_group(archive))
    assert saved.recipe_json == task.recipe_json
    assert p.explain_generation(saved, [15, 0, 15])["signal_max_error"] < 1e-12
