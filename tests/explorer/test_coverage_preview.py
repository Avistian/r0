"""Explorer coverage selections are the real online stream's addressed tasks."""

import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.explorer.lib.coverage_preview import preview_coverage_request


def _plan() -> g.CoveragePlan:
    task = p.LinearRecipe(rows=16, context_rows=8, features=2, signal_features=2, active_features=2)
    return g.CoveragePlan(
        tuple(
            g.CoverageStratum(
                key,
                g.RunRequest(task, seed, 1, 30, 8_000_000, sampling=g.RecipeSampling("polynomial")),
                weight=weight,
                minimum=minimum,
            )
            for key, weight, minimum, seed in (("a", 4, 1, 42), ("b", 2, 2, 81), ("c", 1, 0, 9))
        ),
        total=7,
        start=10,
        shard_size=2,
    )


def test_preview_matches_every_online_position_and_preserves_quotas() -> None:
    plan = _plan()
    document = json.loads(plan.to_json())
    selected: list[str] = []
    with g.OnlineCoverageStream(plan, workers=1) as stream:
        for item in stream:
            request_document, receipt = preview_coverage_request(document, position=item.position)
            request = g.request_from_dict(request_document)
            assert request.start == item.task_id
            assert receipt["stratum"] == item.stratum
            assert receipt["task_id"] == item.task_id
            assert receipt["effective_plan_id"] == plan.identity
            assert receipt["original_plan_id"] == plan.identity
            assert receipt["accepted_by_source"] is None
            assert receipt["training_consumed"] == 0
            assert sum(receipt["planned_prefix"].values()) == item.position + 1
            selected.append(receipt["stratum"])
            with g.OnlineDatasetStream(request, workers=1) as preview_stream:
                preview = next(preview_stream)
                assert preview.task.recipe_json == item.task.recipe_json
                for field in ("inputs", "targets", "scores", "context_indices", "query_indices"):
                    assert torch.equal(getattr(preview.task, field), getattr(item.task, field))
                preview_stream.acknowledge(preview.task_id, used_for_training=False)
            stream.acknowledge(item.task_id, used_for_training=False)
    assert Counter(selected) == {a.key: a.count for a in g.coverage_allocations(plan)}
    assert document == json.loads(plan.to_json())


def test_seed_override_has_explicit_plan_identity_and_keeps_addressing() -> None:
    plan = _plan()
    changed = replace(
        plan, strata=tuple(replace(s, request=replace(s.request, seed=27)) for s in plan.strata)
    )
    document, receipt = preview_coverage_request(json.loads(plan.to_json()), position=3, seed=27)
    assert receipt["original_plan_id"] == plan.identity
    assert receipt["effective_plan_id"] == changed.identity
    assert receipt["effective_plan_id"] != plan.identity
    assert document["seed"] == 27
    assert g.coverage_allocations(plan) == g.coverage_allocations(changed)
    with g.OnlineCoverageStream(changed, rank=3, world_size=changed.total) as stream:
        item = next(stream)
        assert (receipt["stratum"], document["start"]) == (item.stratum, item.task_id)


def test_bundled_forest_mixture_preserves_both_strata_and_exact_allocations() -> None:
    raw = json.loads(Path("configs/generation/mlp-population-forest-mixture-cpu.json").read_text())
    plan = g.coverage_plan_from_json(json.dumps(raw))
    selected: list[str] = []
    for position in range(plan.total):
        request, receipt = preview_coverage_request(raw, position=position)
        selected.append(receipt["stratum"])
        original = next(s.request for s in plan.strata if s.key == receipt["stratum"])
        assert original.construction is not None
        assert request["construction"]["controls_json"] == original.construction.controls_json
        assert request["seed"] == original.seed
    assert Counter(selected) == {a.key: a.count for a in g.coverage_allocations(plan)}


@pytest.mark.parametrize("position", [-1, True, 7, 100000, 2**63 - 1])
def test_preview_rejects_out_of_range_positions(position: int) -> None:
    with pytest.raises(ValueError, match="position"):
        preview_coverage_request(json.loads(_plan().to_json()), position=position)
