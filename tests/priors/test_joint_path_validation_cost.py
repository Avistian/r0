"""Repeated operation paths retain custody without rebuilding closed-prefix state."""

import cProfile

import pytest

from r0.modules import priors as p


def decisions(paths: tuple[tuple[str, ...], ...]) -> tuple[p.JointDecision, ...]:
    return tuple(
        p.JointDecision(path, f"identity-{index}", "forced_identity", reason="fixture")
        for index, path in enumerate(paths)
    )


def record(events: tuple[p.JointDecision, ...]) -> p.JointSamplingRecord:
    return p.JointSamplingRecord(
        p.ParameterPreferences(global_policy="quantile"), p.CategoricalPreferences(), events
    )


def test_repeated_operation_paths_do_not_rebuild_closed_prefix_state() -> None:
    events = decisions((("graph", "matrix", "weights"),) * 256)
    profile = cProfile.Profile()
    with profile:
        result = record(events)
    assert result.events == events
    assert result.forced_count == 256
    updates = sum(
        stat.callcount
        for stat in profile.getstats()
        if isinstance(stat.code, str) and stat.code == "<method 'update' of 'set' objects>"
    )
    # The original validator rebuilt unchanged prefix state once per decision.
    assert updates <= 1


@pytest.mark.parametrize(
    ("paths", "accepted"),
    [
        ((("a",), ("a",), ("b",), ("b",)), True),
        ((("a",), ("a",), ("b",), ("b",), ("a",)), False),
        ((("a",), ("a", "b"), ("a",), ("a",)), True),
        ((("a",), ("a", "b"), ("a",), ("a", "b")), False),
        ((("a", "b"), ("a", "b"), ("a", "c"), ("a", "b")), False),
    ],
)
def test_repeated_paths_preserve_reopened_operation_rejection(
    paths: tuple[tuple[str, ...], ...], accepted: bool
) -> None:
    events = decisions(paths)
    if accepted:
        assert record(events).events == events
    else:
        with pytest.raises(ValueError, match="cannot reopen"):
            record(events)
