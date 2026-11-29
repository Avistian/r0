"""Shared routing, independent leaf oracles and two-stream transactional custody."""

import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.generation.lib.tree_ensemble_construction import construct_tree_ensemble
from r0.modules.priors.lib import tree_extension_sampling as sampling
from r0.modules.priors.lib.generator_snapshot import snapshot_generator


@pytest.mark.parametrize(
    "family",
    [
        "hard",
        "soft",
        "hard-pruned",
        "soft-pruned",
        "categorical",
        "categorical-pruned",
        "mixed",
        "mixed-pruned",
    ],
)
def test_routing_is_invariant_to_leaf_stream_and_leaves_match_oracle(
    family: str, monkeypatch: pytest.MonkeyPatch
):
    root = p.SourceRootBase(
        p.SourceRootLaw(
            (
                p.SourceRootCoordinate("gaussian"),
                p.SourceRootCoordinate("categorical", probabilities=(0.2, 0.3, 0.5)),
            )
        )
    )
    task = p.LinearRecipe(rows=16, context_rows=8, features=2, signal_features=2, active_features=2)
    request = p.TreeExtensionRequest(task, families=(family,), min_depth=2, max_depth=2, root=root)
    name = (
        "compile_soft_tree"
        if family.startswith("soft")
        else "categorical_model_tree_recipe"
        if family.startswith("categorical")
        else "mixed_model_tree_recipe"
        if family.startswith("mixed")
        else "model_leaf_tree_recipe"
    )
    original = getattr(sampling, name)
    captured: list[tuple[Any, tuple[p.NetworkAffine, ...]]] = []

    def capture(*args: Any, **kwargs: Any) -> Any:
        if family.startswith("soft"):
            nodes = args[1]
            routing = tuple(n for n in nodes if not isinstance(n, p.NetworkAffine))
            models = tuple(n for n in nodes if isinstance(n, p.NetworkAffine))
        else:
            routing, models = args[1:3], args[3]
        captured.append((routing, models))
        return original(*args, **kwargs)

    monkeypatch.setattr(sampling, name, capture)
    samples: list[sampling.SampledSplitStreamTreeExtension] = []
    for seed in (37, 41):
        sample = p.sample_tree_extension(
            request, rng=np.random.default_rng(29), leaf_rng=np.random.default_rng(seed)
        )
        assert isinstance(sample, sampling.SampledSplitStreamTreeExtension)
        samples.append(sample)
        models = captured[-1][1]
        oracle = np.random.default_rng(seed)
        for model in models:
            kind = request.leaf_families[int(oracle.integers(len(request.leaf_families)))]
            matrix = oracle.normal(0, request.coefficient_scale, (1, 2))
            bias = oracle.normal(0, request.coefficient_scale, 1)
            if kind == "constant":
                matrix[:] = 0
            np.testing.assert_array_equal(model.matrix, matrix)
            np.testing.assert_array_equal(model.bias, bias)
            assert model.activation.kind == (kind if kind in ("tanh", "sin") else "identity")
        assert sample.leaf_final == snapshot_generator(oracle)
    assert captured[0][0] == captured[1][0]
    assert captured[0][1] != captured[1][1]
    assert samples[0].final == samples[1].final
    for sample in samples:
        assert p.sampled_tree_extension_from_dict(json.loads(json.dumps(asdict(sample)))) == sample
        with pytest.raises(ValueError, match="replay"):
            replace(sample, leaf_final=sample.leaf_initial).validate_replay()


def test_late_failure_restores_both_streams_and_alias_is_rejected(monkeypatch: pytest.MonkeyPatch):
    def fail(*args: Any, **kwargs: Any) -> Any:
        raise ValueError("injected failure")

    monkeypatch.setattr(sampling, "compile_soft_tree", fail)
    request = p.TreeExtensionRequest(p.LinearRecipe(), families=("soft",))
    a, b = np.random.default_rng(3), np.random.default_rng(4)
    before = (snapshot_generator(a), snapshot_generator(b))
    with pytest.raises(ValueError, match="injected"):
        p.sample_tree_extension(request, rng=a, leaf_rng=b)
    assert before == (snapshot_generator(a), snapshot_generator(b))
    with pytest.raises(ValueError, match="distinct"):
        p.sample_tree_extension(request, rng=a, leaf_rng=a)


@pytest.mark.parametrize("probability", [0.0, 0.5, 1.0])
def test_ensemble_namespaces_are_literal_and_leaf_streams_always_independent(probability: float):
    data = json.loads(Path("configs/generation/sampled-tree-ensemble-cpu.json").read_text())
    controls = json.loads(data["construction"]["controls_json"])
    controls["members"] = [controls["members"][0]] * 4
    controls["weights"] = []
    controls["coupling"] = asdict(g.TreeEnsembleCoupling(probability, "r0-structure-stream-v2"))
    _, receipt = construct_tree_ensemble(
        g.GraphConstruction(json.dumps(controls), 42), limits=p.CausalLimits(), seed=29, task_id=5
    )
    flags = (
        np.random.default_rng(np.random.SeedSequence([0x434F5550, 42, 29, 5])).random(4)
        < probability
    )
    assert receipt["coupling"]["shared"] == flags.tolist()
    for i, member in enumerate(receipt["members"]):
        namespace = [0x53484152, 42, 29, 5] if flags[i] else [0x454E534D, 42, 29, 5, i]
        expected = p.sample_tree_extension(
            p.tree_extension_request_from_dict(member["request"]),
            rng=np.random.default_rng(np.random.SeedSequence(namespace)),
            leaf_rng=np.random.default_rng(np.random.SeedSequence([0x4C454146, 42, 29, 5, i])),
        )
        assert json.loads(json.dumps(asdict(expected))) == member
    if probability == 1:
        assert all(m["initial"] == receipt["members"][0]["initial"] for m in receipt["members"])
        assert len({json.dumps(m["recipe"], sort_keys=True) for m in receipt["members"]}) == 4


def test_structure_coupling_archive_resume_and_leaf_receipt_tamper(tmp_path: Path):
    from r0.modules.generation.lib.requests import record_matches

    request = g.request_from_dict(
        json.loads(Path("configs/generation/structure-coupled-tree-ensemble-cpu.json").read_text())
    )
    request = replace(request, count=2)
    run = g.run_guarded(request, tmp_path)
    assert run.returncode == 0, run.stderr
    saved = [t for archive in tmp_path.rglob("data-*.zip") for t in g.load_group(archive)]
    assert len(saved) == 2
    record = json.loads(saved[0].recipe_json)
    assert record["construction"]["version"] == "r0-tree-ensemble-construction-v4"
    member = record["construction"]["members"][0]
    member["leaf_final"] = member["leaf_initial"]
    assert not record_matches(record, request, record["task_id"])
    resumed = g.run_guarded(request, tmp_path)
    assert resumed.returncode == 0, resumed.stderr
    assert resumed.summary is not None
    assert resumed.summary["generated"] == 0


def test_extra_snapshot_budget_rejected_before_either_stream_changes():
    request = p.TreeExtensionRequest(p.LinearRecipe())
    a, b = np.random.default_rng(3), np.random.default_rng(4)
    before = (snapshot_generator(a), snapshot_generator(b))
    with pytest.raises(ValueError, match="limits"):
        p.sample_tree_extension(
            request, rng=a, leaf_rng=b, limits=p.CausalLimits(working_bytes=2**21)
        )
    assert before == (snapshot_generator(a), snapshot_generator(b))


def test_structure_coupling_preserves_sampled_size_selection_and_weights():
    data = json.loads(
        Path("configs/generation/structure-coupled-tree-ensemble-cpu.json").read_text()
    )
    controls = json.loads(data["construction"]["controls_json"])
    controls["weights"] = []
    controls["prior"] = asdict(
        g.TreeEnsemblePrior(min_members=2, max_members=4, weight_law="dirichlet")
    )
    coupled = construct_tree_ensemble(
        g.GraphConstruction(json.dumps(controls), 42), limits=p.CausalLimits(), seed=29, task_id=5
    )[1]
    del controls["coupling"]
    independent = construct_tree_ensemble(
        g.GraphConstruction(json.dumps(controls), 42), limits=p.CausalLimits(), seed=29, task_id=5
    )[1]
    assert coupled["selected_templates"] == independent["selected_templates"]
    assert coupled["weights"] == independent["weights"]
