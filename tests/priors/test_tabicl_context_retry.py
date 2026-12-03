"""Explicit r0 context adaptation retains source retries without query-based repair."""

import json
from dataclasses import replace

import pytest
import torch

from r0.modules import priors as p


def context_request(*, classification: bool = False, context: int = 8):
    return p.TabICLRetryRequest(
        p.TabICLSourceRequest(
            p.TabICLAddressing(0, 7, 3, 2),
            p.TabICLShapeOptions(
                min_features=2,
                max_features=4,
                min_seq_len=None,
                max_seq_len=16,
                min_train_size=context,
                max_train_size=context + 1,
            ),
            max_classes=2 if classification else 0,
        ),
        max_attempts=2,
        version="tabicl-retry-request-context-v2",
    )


def test_context_retry_never_repairs_collapsed_context_from_query_rows() -> None:
    recipe = p.sample_tabicl_retried_source(
        context_request(classification=True, context=1),
        task_id=3,
        episode_seed=33,
    )
    assert recipe.exhausted
    assert len(recipe.attempts) == 2
    for attempt in recipe.attempts:
        assert attempt.postprocess.reason == "no-features"  # one context row has no varying column
        assert attempt.postprocess.attempted_permutations == ()
        assert attempt.postprocess.row_permutation == tuple(range(16))
        assert attempt.filter_record is None
    emitted = p.generate_task(recipe, seed=33, task_id=3)
    restored = p.recipe_from_dict(json.loads(emitted.recipe_json)["recipe"])
    replay = p.generate_task(restored, seed=33, task_id=3)
    assert replay.recipe_json == emitted.recipe_json
    assert torch.equal(replay.targets, emitted.targets)
    with pytest.raises(ValueError, match="postprocess options"):
        replace(recipe, request=replace(recipe.request, version="tabicl-retry-request-r0-v1"))


def test_signal_evidence_binds_context_rows_and_frozen_archive_replay() -> None:
    request = replace(
        context_request(),
        filters=p.TabICLFilterOptions(filter_unpredictable_datasets=True),
    )
    recipe = p.sample_tabicl_retried_source(request, task_id=3, episode_seed=33)
    task = p.generate_task(recipe, seed=33, task_id=3)
    evidence = recipe.attempts[-1].filter_record
    assert evidence is not None
    assert evidence.forest is not None
    assert len(evidence.forest.oob) == recipe.shape.context_rows
    evidence.validate_replay(
        task.inputs.numpy()[: recipe.shape.context_rows],
        task.targets.numpy()[: recipe.shape.context_rows],
    )
    restored = p.recipe_from_dict(json.loads(task.recipe_json)["recipe"])
    assert p.generate_task(restored, seed=33, task_id=3).recipe_json == task.recipe_json
