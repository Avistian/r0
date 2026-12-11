"""Public plan validation scans all ownership events without repeated tuple lengths."""

import cProfile
from dataclasses import replace

import numpy as np
import pytest

from r0.modules import priors as p


def fixture() -> tuple[p.JointWidthPlan, p.JointSamplingRecord]:
    context = p.JointSamplingContext(np.random.default_rng(42))
    plan = p.sample_joint_widths(context, "wanted", converter_channels=(0,))
    record = context.freeze()
    suffix = tuple(
        p.JointDecision(("elsewhere",), f"identity-{index}", "forced_identity", reason="fixture")
        for index in range(512)
    )
    return plan, replace(record, events=(*record.events, *suffix))


def test_exact_operation_tuple_length_is_computed_once_per_scan() -> None:
    plan, record = fixture()
    profile = cProfile.Profile()
    with profile:
        plan.validate(record)
    calls = sum(
        stat.callcount
        for stat in profile.getstats()
        if isinstance(stat.code, str) and stat.code == "<built-in method builtins.len>"
    )
    # The original scan calls len(operation) for every unrelated event too.
    assert calls < 100


def test_reopened_corrupt_prefix_cannot_hide_after_unrelated_events() -> None:
    plan, record = fixture()
    extra = p.JointDecision(plan.operation, "extra", "forced_identity", reason="fixture")
    object.__setattr__(record, "events", (*record.events, extra))
    with pytest.raises(ValueError, match="exactly one decision per node"):
        plan.validate(record)
    with pytest.raises(ValueError, match="cannot reopen"):
        record.__post_init__()


def test_descendants_and_absent_prefix_keep_ownership_rejection() -> None:
    plan, record = fixture()
    descendant = p.JointDecision(
        (*plan.operation, "child"), "extra", "forced_identity", reason="fixture"
    )
    nested = replace(record, events=(record.events[0], descendant, *record.events[1:]))
    with pytest.raises(ValueError, match="exactly one decision per node"):
        plan.validate(nested)
    with pytest.raises(ValueError, match="exactly one decision per node"):
        replace(plan, operation=("absent",)).validate(record)


def test_unusual_operation_tuple_keeps_original_length_observations() -> None:
    class Path(tuple[str, ...]):
        length_calls = 0

        def __len__(self) -> int:
            type(self).length_calls += 1
            return super().__len__()

    plan, record = fixture()
    operation = Path(plan.operation)
    object.__setattr__(plan, "operation", operation)
    plan.validate(record)
    assert Path.length_calls == len(record.events)
