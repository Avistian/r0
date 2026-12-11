"""Public joint records retain operation contiguity with linear prefix ownership."""

import cProfile
import itertools
from dataclasses import replace

import pytest

from r0.modules import priors as p


def record(paths: tuple[tuple[str, ...], ...]) -> p.JointSamplingRecord:
    return p.JointSamplingRecord(
        p.ParameterPreferences(global_policy="quantile"),
        p.CategoricalPreferences(),
        tuple(
            p.JointDecision(path, f"r{i}", "forced_identity", reason="fixture")
            for i, path in enumerate(paths)
        ),
    )


def oracle(paths: tuple[tuple[str, ...], ...]) -> bool:
    """Independent interval characterization: every prefix owns contiguous events."""
    positions: dict[tuple[str, ...], list[int]] = {}
    for i, path in enumerate(paths):
        for depth in range(1, len(path) + 1):
            positions.setdefault(path[:depth], []).append(i)
    return all(indices[-1] - indices[0] + 1 == len(indices) for indices in positions.values())


def test_nested_operation_ownership_matches_independent_interval_oracle() -> None:
    choices = (("a",), ("a", "b"), ("a", "c"), ("z",))
    for paths in itertools.product(choices, repeat=4):
        if oracle(paths):
            assert len(record(paths).events) == 4
        else:
            with pytest.raises(ValueError, match="cannot reopen"):
                record(paths)


def test_validation_no_longer_builds_closed_prefix_sets_per_operation() -> None:
    paths = tuple(("graph", f"node{i}", "function", "weights") for i in range(256))
    profile = cProfile.Profile()
    with profile:
        record(paths)
    updates = sum(
        s.callcount
        for s in profile.getstats()
        if isinstance(s.code, str) and "'update' of 'set'" in s.code
    )
    assert updates == 0


def test_mutated_event_reopening_is_still_checked_at_public_boundary() -> None:
    value = record((("a",), ("b",), ("c",)))
    object.__setattr__(value.events[-1], "operation", ("a",))
    with pytest.raises(ValueError, match="cannot reopen"):
        replace(value)


def test_exotic_path_preserves_legacy_validation() -> None:
    value = record((("a",), ("b",), ("c",)))
    object.__setattr__(value.events[-1], "operation", ["a"])
    with pytest.raises(TypeError, match="unhashable"):
        replace(value)
