"""Real source tables preserve shared controls across failed full-table attempts."""

import json
from dataclasses import replace

import pytest
import torch

from r0.modules import priors as p
from r0.modules.priors.lib.tabicl_addressing import TabICLAddressing
from r0.modules.priors.lib.tabicl_retry_execution import TabICLRetryExhausted
from r0.modules.priors.lib.tabicl_retry_records import TabICLRetryAttempt
from r0.modules.priors.lib.tabicl_retry_request import TabICLRetryRequest
from r0.modules.priors.lib.tabicl_retry_sampling import sample_tabicl_retried_source
from r0.modules.priors.lib.tabicl_shape_options import TabICLShapeOptions
from r0.modules.priors.lib.tabicl_source_binding import inner_binding
from r0.modules.priors.lib.tabicl_source_request import TabICLSourceRequest


def retry_request(*, classification: bool = False, context: int = 8, attempts: int = 2):
    return TabICLRetryRequest(
        TabICLSourceRequest(
            TabICLAddressing(0, 7, 3, 2),
            TabICLShapeOptions(
                min_features=2,
                max_features=4,
                min_seq_len=None,
                max_seq_len=16,
                min_train_size=context,
                max_train_size=context + 1,
            ),
            max_classes=2 if classification else 0,
        ),
        max_attempts=attempts,
    )


def test_real_regression_accepts_first_postprocessed_candidate():
    result = sample_tabicl_retried_source(retry_request(), task_id=3, episode_seed=33)
    assert result.accepted
    assert not result.exhausted
    assert len(result.attempts) == 1
    assert result.attempts[0].filter_record is not None
    assert result.attempts[0].filter_record.reason == "disabled"
    result.validate_custody()


def test_real_impossible_class_split_retries_fresh_mechanisms_then_exhausts():
    result = sample_tabicl_retried_source(
        retry_request(classification=True, context=1), task_id=3, episode_seed=33
    )
    assert not result.accepted
    assert result.exhausted
    assert len(result.attempts) == 2
    first, second = result.attempts
    assert first.postprocess.reason == second.postprocess.reason == "class-split"
    assert len(first.postprocess.attempted_permutations) == 10
    assert len(second.postprocess.attempted_permutations) == 10
    assert first.filter_record is second.filter_record is None
    a = inner_binding(first.inner, result.address)
    b = inner_binding(second.inner, result.address)
    assert a[0] == b[0]  # Shared group/subgroup, including family and architecture prior.
    assert a[1] == b[1]  # Shape and raw carrier stay fixed.
    assert a[3] != b[3]  # Row innovations have a genuinely different identity.
    assert a[4] != b[4]  # Mechanism construction streams also differ.
    emitted = p.generate_task(result, seed=33, task_id=3)
    assert json.loads(emitted.recipe_json)["seed"] == 33
    assert json.loads(emitted.mechanism_json)["exhausted"] is True
    assert torch.equal(emitted.context_indices, torch.tensor([0]))
    assert torch.equal(emitted.query_indices, torch.arange(1, 16))
    restored = p.recipe_from_dict(json.loads(emitted.recipe_json)["recipe"])
    replayed = p.generate_task(restored, seed=33, task_id=3)
    assert replayed.recipe_json == emitted.recipe_json
    assert torch.equal(replayed.inputs, emitted.inputs)
    assert torch.equal(replayed.targets, emitted.targets)
    with pytest.raises(ValueError, match="stopped before"):
        replace(result, attempts=(first,))


def test_strict_real_exhaustion_carries_candidate():
    with pytest.raises(TabICLRetryExhausted) as exc:
        sample_tabicl_retried_source(
            replace(retry_request(classification=True, context=1, attempts=1), exhaustion="raise"),
            task_id=3,
            episode_seed=33,
        )
    assert len(exc.value.attempts) == 1
    attempt = exc.value.attempts[0]
    assert isinstance(attempt, TabICLRetryAttempt)
    assert attempt.postprocess.reason == "class-split"
