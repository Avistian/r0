"""Finite six-role M1 caller-profile composition; no source-equivalence claim."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch
from m2_composition_walkthrough import bindings

from r0.modules import generation as g
from r0.modules import priors as p

WEIGHTS = {
    "base-scm": 50,
    "decision-tree": 10,
    "extra-trees": 10,
    "gradient-boosting": 10,
    "random-forest": 10,
    "direct-random-forest": 10,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    request = g.categorical_source_request(
        tuple((b.role, WEIGHTS[b.role], b.request) for b in bindings() if b.role in WEIGHTS),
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
        if len(selected_ids) == 6:
            break
    assert len(selected_ids) == 6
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
        "scope": "six-role finite caller-profile composition",
        "weights": WEIGHTS,
        "selection_oracle": selections,
        "cases": results,
        "selection_design": "first addressed task ID per role; not an unbiased campaign quota",
        "source_profile_equivalence": "NOT_VERIFIED",
        "training": "NOT_RUN",
    }
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print("Six M1 roles passed independent selection, saved/online, replay and resume")


if __name__ == "__main__":
    main()
