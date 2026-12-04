"""Training selection depends on labeled context, never the episode query labels."""

import numpy as np
import pytest

from r0.modules import priors as p


@pytest.mark.parametrize("classification", [False, True])
def test_context_quality_decision_ignores_query_labels_and_query_only_variation(
    classification: bool,
) -> None:
    policy = p.SourceQualityPolicy(
        "op",
        signal_check=False,
        require_class_match=False,
        version="source-quality-policy-context-v2",
    )
    x = np.column_stack((np.arange(12.0), np.r_[np.zeros(8), np.arange(4.0)]))
    y = np.tile([0, 1], 6).astype(np.int64) if classification else np.tile([0.0, 1.0], 6)
    context, query = np.arange(8), np.arange(8, 12)
    original = p.assess_source_quality(x, y, context, query, policy, attempt=0, retain_coin=0.1)
    assert original.accepted
    assert original.columns == (0,)
    y[query] = 7
    changed = p.assess_source_quality(x, y, context, query, policy, attempt=0, retain_coin=0.1)
    assert changed == original


def test_frozen_context_signal_evidence_replays_after_query_label_mutation() -> None:
    policy = p.SourceQualityPolicy(
        "a1",
        require_class_match=False,
        version="source-quality-policy-context-v2",
    )
    x = np.arange(128.0).reshape(-1, 1)
    y = (x[:, 0] > 63).astype(np.int64)
    context, query = np.arange(0, 128, 2), np.arange(1, 128, 2)
    original = p.assess_source_quality(x, y, context, query, policy, attempt=0, retain_coin=0.1)
    assert original.accepted
    y[query] = 1 - y[query]
    changed = p.assess_source_quality(x, y, context, query, policy, attempt=0, retain_coin=0.1)
    assert changed == original
    replay = p.assess_source_quality(
        x,
        y,
        context,
        query,
        policy,
        attempt=0,
        retain_coin=0.1,
        frozen_filter=original.filter_record,
        replay=True,
    )
    assert replay == original


def test_context_policy_refuses_query_class_matching() -> None:
    with pytest.raises(ValueError, match="query class matching"):
        p.SourceQualityPolicy("kumo", version="source-quality-policy-context-v2")
