"""Exact Table 2 law, structural identity checks and unverified profile custody."""

import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.generation.lib.requests import generate_requested
from r0.modules.priors.lib.m2_outer_contract import WEIGHTS
from r0.modules.priors.lib.outer_selection import unwrap_source_selection


def bindings():
    task = p.LinearRecipe(
        rows=16,
        context_rows=8,
        features=1,
        signal_features=1,
        active_features=1,
        task_type="binary",
        classes=2,
    )
    root = p.FunctionalCausalNode(
        (), p.FrozenLinearFunction(((1.0,), (2.0,))), p.JointRootBase("gaussian", 1)
    )
    graph = p.FunctionalCausalRecipe(task, (root,), ((0, 0),), ((0, 1),))
    recipes: dict[str, p.FunctionalCausalRecipe | p.MitraRecipe | p.DirectForestRecipe] = {
        "base-scm": graph,
        "hybrid-scm": graph,
    }
    for key, family in (
        ("decision-tree", "dt"),
        ("extra-trees", "extra_trees"),
        ("gradient-boosting", "gbdt"),
        ("random-forest", "rf"),
    ):
        recipes[key] = p.MitraRecipe(
            plan=p.PopulationTreePlan(
                family=family, task="classification", rows=16, depth=2, estimators=2
            ),
            rows=16,
            context_rows=8,
        )
    recipes["direct-random-forest"] = p.DirectForestRecipe(
        plan=p.RecursiveForestPlan(
            input_width=1,
            intervals=((-3.0, 3.0),),
            estimators=2,
            min_depth=1,
            max_depth=2,
            task="classification",
            classes=2,
            class_assignment="random-start-cycle",
            leaf_mean=(),
            leaf_scale=(),
            tie_break="smallest",
        ),
        rows=16,
        context_rows=8,
    )
    return tuple(
        g.M2ComponentBinding(
            key,
            g.RunRequest(recipe, seed=1, count=1, max_seconds=30, max_bytes=8_000_000),
            "tiny-test-" + key,
            "authored test fixture",
            "Not a paper profile; SCM roles share an authored graph; small explicit tree settings.",
        )
        for key, recipe in recipes.items()
    )


def request():
    return g.mitra_v2_classification_request(
        bindings(), seed=57, selector_seed=30, count=1, require_fresh=False
    )


def test_draw_oracle_roundtrip_and_no_fit(monkeypatch: pytest.MonkeyPatch):
    run = request()

    def forbidden(*args: Any, **kwargs: Any):
        raise AssertionError("planning/replay must not generate or fit")

    monkeypatch.setattr("r0.modules.generation.lib.requests.generate_requested", forbidden)
    assert g.request_from_dict(asdict(run)) == run
    cumulative = np.cumsum([WEIGHTS[k] for k in sorted(WEIGHTS)])
    for task_id in (0, 1, 7, 101, 99_999_999):
        _, receipt = g.select_categorical_request(run, task_id)
        rng = np.random.Generator(
            np.random.PCG64(np.random.SeedSequence([0x4F55544552, 30, 57, task_id]))
        )
        ticket = int(rng.integers(100))
        expected = sorted(WEIGHTS)[int(np.searchsorted(cumulative, ticket, side="right"))]
        assert receipt["ticket"] == ticket
        assert receipt["selected"] == expected
        assert receipt == g.select_categorical_request(replace(run, start=task_id), task_id)[1]
        assert receipt["policy"]["source_contract"]["status"] == "caller-declared-unverified"


def test_saved_archive_replays_without_backend_and_keeps_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    run = request()
    # Exercise a real fitted component, rather than only an authored graph.
    task_id = next(
        i
        for i in range(100)
        if g.select_categorical_request(run, i)[1]["selected"] == "decision-tree"
    )
    run = replace(run, start=task_id)
    selected, _ = g.select_categorical_request(run, task_id)
    actual = generate_requested(run, task_id)
    expected = generate_requested(selected, task_id)
    assert torch.equal(actual.inputs, expected.inputs)
    assert torch.equal(actual.targets, expected.targets)
    assert unwrap_source_selection(actual).recipe_json == expected.recipe_json
    assert g.run_generation(run, tmp_path).completed == 1
    paths = sorted(tmp_path.rglob("data-*.zip"))
    before = [hashlib.sha256(path.read_bytes()).hexdigest() for path in paths]

    def forbidden(*args: Any, **kwargs: Any):
        raise AssertionError("archive replay must not fit")

    monkeypatch.setattr("sklearn.tree.DecisionTreeClassifier.fit", forbidden)
    for path in paths:
        for task in g.load_group(path):
            clean = unwrap_source_selection(task)
            source = json.loads(clean.recipe_json)
            restored = p.recipe_from_dict(source["recipe"])
            replay = p.generate_task(restored, seed=source["seed"], task_id=source["task_id"])
            assert torch.equal(replay.inputs, clean.inputs)
            assert torch.equal(replay.targets, clean.targets)
            raw = json.loads(task.recipe_json)
            raw["outer_selection"]["policy"]["source_contract"]["profiles"]["base-scm"][
                "limitations"
            ] = "altered"
            with pytest.raises(ValueError, match="digest"):
                replace(task, recipe_json=json.dumps(raw))
    assert g.run_generation(run, tmp_path).attempted == 0
    assert before == [hashlib.sha256(path.read_bytes()).hexdigest() for path in paths]


def test_role_and_qualification_rejections():
    entries = bindings()
    with pytest.raises(ValueError, match="limitations"):
        g.mitra_v2_classification_request(
            (replace(entries[0], limitations=""), *entries[1:]),
            seed=0,
            count=1,
            require_fresh=False,
        )
    tree = next(c for c in entries if c.role == "decision-tree")
    bad = tuple(
        replace(c, request=tree.request) if c.role == "random-forest" else c for c in entries
    )
    with pytest.raises(ValueError, match="family"):
        g.mitra_v2_classification_request(bad, seed=0, count=1, require_fresh=False)
    with pytest.raises(ValueError, match="fresh"):
        g.mitra_v2_classification_request(entries, seed=0, count=1)
    run = request()
    raw = asdict(run)
    controls = json.loads(raw["construction"]["controls_json"])
    controls["components"][0]["weight"] += 1
    raw["construction"]["controls_json"] = json.dumps(controls)
    with pytest.raises(ValueError, match="35:35"):
        g.request_from_dict(raw)


def test_classification_and_strict_receipt_schema():
    entries = bindings()
    tree = next(c for c in entries if c.role == "decision-tree")
    assert isinstance(tree.request.recipe, p.MitraRecipe)
    regression = replace(
        tree.request.recipe, plan=replace(tree.request.recipe.plan, task="regression")
    )
    bad = tuple(
        replace(c, request=replace(c.request, recipe=regression)) if c.role == tree.role else c
        for c in entries
    )
    with pytest.raises(ValueError, match="classification"):
        g.mitra_v2_classification_request(bad, seed=0, count=1, require_fresh=False)
    from r0.modules.priors.lib.m2_outer_contract import validate_contract

    construction = request().construction
    assert construction is not None
    raw = json.loads(construction.controls_json)
    raw["components"][0]["request"] = None
    with pytest.raises(ValueError, match="malformed"):
        validate_contract(raw)
