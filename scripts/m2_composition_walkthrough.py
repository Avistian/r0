"""Finite seven-role M2 caller-profile composition; no source-equivalence claim."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

from r0.modules import generation as g
from r0.modules import priors as p

WEIGHTS = {
    "base-scm": 35,
    "hybrid-scm": 35,
    "decision-tree": 6,
    "extra-trees": 6,
    "gradient-boosting": 6,
    "random-forest": 6,
    "direct-random-forest": 6,
}


def bindings():
    controls = p.LinearRecipe(
        rows=32,
        context_rows=16,
        features=1,
        signal_features=1,
        active_features=1,
        task_type="binary",
        classes=2,
    )
    root = p.FunctionalCausalNode(
        (), p.FrozenLinearFunction(((1.0,), (0.5,))), p.JointRootBase("gaussian", 1)
    )
    nonlinear = p.sample_network(
        p.NetworkSamplingRequest(
            2, (2, 2), families=("dense",), activations=(p.CausalActivation("tanh"),), dropout=0.0
        ),
        named_rng=np.random.default_rng(42),
        raw_rng=np.random.default_rng(43),
    ).function
    tree = p.FrozenTreeFunction(2, ((0,),), ((0.0,),), (((-1.0, 0.5), (1.0, -0.5)),))
    recipes = {}
    for role, first in (("base-scm", nonlinear), ("hybrid-scm", tree)):
        nodes = (
            root,
            p.FunctionalCausalNode((0,), first),
            p.FunctionalCausalNode((1,), nonlinear),
        )
        recipes[role] = p.FunctionalCausalRecipe(controls, nodes, ((0, 0),), ((2, 1),))
    for role, family in (
        ("decision-tree", "dt"),
        ("extra-trees", "extra_trees"),
        ("gradient-boosting", "gbdt"),
        ("random-forest", "rf"),
    ):
        recipes[role] = p.MitraRecipe(
            plan=p.PopulationTreePlan(
                family=family, task="classification", rows=32, depth=2, estimators=2
            ),
            rows=32,
            context_rows=16,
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
        rows=32,
        context_rows=16,
    )
    return tuple(
        g.M2ComponentBinding(
            role,
            g.RunRequest(recipe, seed=1, count=1, max_seconds=120, max_bytes=16_000_000),
            "finite-authored-" + role,
            "Mitra-v2 Table2 role only; caller-authored finite profile",
            "Not a source profile. Fixed SCM mechanisms; tiny explicit tree settings. "
            "Hybrid adds a tree node; source portfolio and hyperpriors are unverified.",
        )
        for role, recipe in recipes.items()
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    request = g.mitra_v2_classification_request(
        bindings(),
        seed=57,
        selector_seed=30,
        count=1,
        require_fresh=False,
        max_seconds=120,
        max_bytes=16_000_000,
    )
    assert g.request_from_dict(asdict(request)) == request
    (args.out / "request.json").write_text(json.dumps(asdict(request), indent=2) + "\n")
    selected_ids = {}
    roles = sorted(WEIGHTS)
    cumulative = np.cumsum([WEIGHTS[key] for key in roles])
    selections = []
    for task_id in range(1000):
        _, receipt = g.select_categorical_request(request, task_id)
        rng = np.random.Generator(
            np.random.PCG64(np.random.SeedSequence([0x4F55544552, 30, 57, task_id]))
        )
        ticket = int(rng.integers(100))
        expected = roles[int(np.searchsorted(cumulative, ticket, side="right"))]
        assert receipt["ticket"] == ticket
        assert receipt["selected"] == expected
        selections.append({"task_id": task_id, "ticket": ticket, "role": expected})
        selected_ids.setdefault(expected, task_id)
        if len(selected_ids) == 7:
            break
    assert len(selected_ids) == 7
    results = []
    for role, task_id in selected_ids.items():
        run = replace(request, start=task_id)
        root = args.out / role
        result = g.run_generation(run, root)
        assert result.completed == 1
        assert result.failed == 0
        task = next(g.load_group(next(root.rglob("data-*.zip"))))
        with g.OnlineDatasetStream(run) as stream:
            item = next(stream)
            torch.testing.assert_close(task.inputs, item.task.inputs, rtol=0, atol=0)
            torch.testing.assert_close(task.targets, item.task.targets, rtol=0, atol=0)
            assert task.recipe_json == item.task.recipe_json
            stream.acknowledge(item.task_id, used_for_training=False)
        raw = json.loads(task.recipe_json)
        restored = p.recipe_from_dict(raw["recipe"])
        replay = p.generate_task(restored, seed=raw["seed"], task_id=raw["task_id"])
        torch.testing.assert_close(task.inputs, replay.inputs, rtol=0, atol=0)
        torch.testing.assert_close(task.targets, replay.targets, rtol=0, atol=0)
        assert g.run_generation(run, root).attempted == 0
        results.append(
            {
                "role": role,
                "task_id": task_id,
                "saved_online": "PASS",
                "frozen_replay": "PASS",
                "resume_new_attempts": 0,
                "source_profile": "CALLER_DECLARED_UNVERIFIED",
            }
        )
    report = {
        "scope": "seven-role finite caller-profile composition",
        "weights": WEIGHTS,
        "selection_oracle": selections,
        "cases": results,
        "selection_design": "first addressed task ID per role; not an unbiased campaign quota",
        "source_profile_equivalence": "NOT_VERIFIED",
        "training": "NOT_RUN",
    }
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print("Seven M2 roles passed independent selection, saved/online, replay and resume")


if __name__ == "__main__":
    main()
