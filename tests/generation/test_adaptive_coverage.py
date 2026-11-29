"""Literal adaptive decisions, bounded changes, and feedback custody."""

import json
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.generation.lib.adaptive_coverage import (
    AdaptiveCoveragePolicy,
    SealedCoverageFeedback,
    adaptive_coverage_from_json,
    advance_adaptive_coverage,
    replay_adaptive_coverage,
)


def policy(total: int = 10) -> AdaptiveCoveragePolicy:
    request = g.RunRequest(
        p.LinearRecipe(rows=16, context_rows=8, features=1, signal_features=1, active_features=1),
        seed=5,
        count=1,
        group_size=1,
        max_seconds=30,
        max_bytes=8_000_000,
        sampling=g.RecipeSampling("polynomial"),
    )
    return AdaptiveCoveragePolicy(
        g.CoveragePlan(tuple(g.CoverageStratum(k, request) for k in ("a", "b")), total),
        exploration_ppm=200_000,
        smoothing_ppm=500_000,
        max_step_ppm=100_000,
    )


def test_literal_deficit_update_and_exploration_smoothing_cap() -> None:
    initial = replay_adaptive_coverage(policy())
    feedback = SealedCoverageFeedback(initial.plan.identity, "a" * 64, (("a", 0, 5), ("b", 5, 0)))
    result = replay_adaptive_coverage(policy(), (feedback,))
    # Cumulative 0:5; desired accepted counts at horizon 15 are 7.5:7.5.
    # Deficits 7.5:2.5 -> .75:.25 -> exploration .7:.3 -> smoothing .6:.4.
    assert result.probabilities == (("1/2", "1/2"), ("3/5", "2/5"))
    assert [s.minimum for s in result.plan.strata] == [6, 4]
    assert result.plan.start == 10
    assert result.cumulative_committed == (("a", 0), ("b", 5))
    capped_policy = replace(policy(), max_step_ppm=50_000)
    capped = replay_adaptive_coverage(capped_policy, (feedback,))
    assert capped.probabilities[-1] == ("11/20", "9/20")
    assert sum(map(Fraction, capped.probabilities[-1])) == 1
    assert adaptive_coverage_from_json(result.to_json()) == result


def test_multiround_caps_floors_and_exact_probability_history() -> None:
    request = replace(policy(), max_updates=3, max_proposals=40)
    state = replay_adaptive_coverage(request)
    for _ in range(3):
        a, b = state.plan.strata
        feedback = SealedCoverageFeedback(
            state.plan.identity, "b" * 64, (("a", 0, a.minimum), ("b", b.minimum, 0))
        )
        old = list(map(Fraction, state.probabilities[-1]))
        state = replay_adaptive_coverage(request, (*state.feedback, feedback))
        current = list(map(Fraction, state.probabilities[-1]))
        assert sum(current) == 1
        assert min(current) >= Fraction(1, 10)
        assert max(abs(x - y) for x, y in zip(current, old, strict=True)) <= Fraction(1, 10)
        assert all(s.minimum >= 1 for s in state.plan.strata)
        assert sum(s.minimum for s in state.plan.strata) == 10
    assert state.plan.start == 30
    assert len(state.probabilities) == 4
    with pytest.raises(ValueError, match="update cap"):
        replay_adaptive_coverage(request, (*state.feedback, state.feedback[-1]))
    with pytest.raises(ValueError, match="proposal cap"):
        replay_adaptive_coverage(replace(request, max_proposals=30), state.feedback)


@pytest.mark.parametrize(
    "counts", [(("a", 0, 4), ("b", 5, 0)), (("a", 0, 5),), (("a", 0, 5), ("x", 5, 0))]
)
def test_unaccounted_or_unknown_terminal_counts(counts: Any) -> None:
    initial = replay_adaptive_coverage(policy())
    with pytest.raises(ValueError, match="every terminal proposal"):
        replay_adaptive_coverage(
            policy(), (SealedCoverageFeedback(initial.plan.identity, "a" * 64, counts),)
        )


def test_wrong_parent_and_tampered_results() -> None:
    initial = replay_adaptive_coverage(policy())
    with pytest.raises(ValueError, match="preceding round"):
        replay_adaptive_coverage(
            policy(), (SealedCoverageFeedback("0" * 64, "a" * 64, (("a", 5, 0), ("b", 5, 0))),)
        )
    for field in ("probabilities", "cumulative_committed", "plan", "signal"):
        raw = json.loads(initial.to_json())
        raw[field] = None
        with pytest.raises(ValueError, match="complete replay"):
            adaptive_coverage_from_json(json.dumps(raw))


def test_feedback_requires_real_terminal_output(tmp_path: Path) -> None:
    state = replay_adaptive_coverage(policy(2))
    with pytest.raises(ValueError, match="persisted plan"):
        advance_adaptive_coverage(state, tmp_path)
    assert g.run_coverage_shard(state.plan, 0, tmp_path).returncode == 0
    with pytest.raises(ValueError, match="terminal outcomes"):
        advance_adaptive_coverage(state, tmp_path)
    assert g.run_coverage_shard(state.plan, 1, tmp_path).returncode == 0
    next_state = advance_adaptive_coverage(state, tmp_path)
    assert next_state.cumulative_committed == (("a", 1), ("b", 1))
    assert next_state.plan.start == 2
    g.verify_adaptive_feedback(next_state, (tmp_path,))
    forged = replay_adaptive_coverage(
        state.policy,
        (replace(next_state.feedback[0], counts=(("a", 0, 1), ("b", 1, 0))),),
    )
    # An arithmetically consistent receipt is not authenticated source evidence.
    assert adaptive_coverage_from_json(forged.to_json()) == forged
    with pytest.raises(ValueError, match="sealed source output"):
        g.verify_adaptive_feedback(forged, (tmp_path,))
    assert advance_adaptive_coverage(state, tmp_path) == next_state
    assert (tmp_path / "coverage-seal.json").exists()
    with pytest.raises(ValueError, match="sealed"):
        g.run_coverage_shard(state.plan, 0, tmp_path)
    # Editing terminal bytes cannot silently change an already-used feedback round.
    (tmp_path / "extra.txt").write_text("tamper")
    with pytest.raises(ValueError, match="contents changed"):
        advance_adaptive_coverage(state, tmp_path)


def test_cap_rejection_does_not_seal_output(tmp_path: Path) -> None:
    state = replay_adaptive_coverage(replace(policy(2), max_proposals=2))
    with pytest.raises(ValueError, match="proposal cap"):
        advance_adaptive_coverage(state, tmp_path)
    assert not (tmp_path / "coverage-seal.json").exists()


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("exploration_ppm", 0),
        ("smoothing_ppm", True),
        ("max_step_ppm", 1_000_001),
        ("max_updates", 129),
        ("max_proposals", 9),
    ],
)
def test_invalid_controls(field: str, value: Any) -> None:
    with pytest.raises(ValueError, match="adaptive"):
        replace(policy(), **{field: value})


def test_lattice_bounds_arithmetic_for_128_adversarial_updates() -> None:
    base = policy(31)
    template = replace(
        base.template,
        strata=(*base.template.strata, replace(base.template.strata[0], key="c", weight=7)),
    )
    request = replace(base, template=template, max_updates=128, max_step_ppm=1)
    state = replay_adaptive_coverage(request)
    history: list[SealedCoverageFeedback] = []
    for index in range(128):
        feedback = SealedCoverageFeedback(
            state.plan.identity,
            "a" * 64,
            tuple(
                (s.key, 0 if j == index % 3 else s.minimum, s.minimum if j == index % 3 else 0)
                for j, s in enumerate(state.plan.strata)
            ),
        )
        history.append(feedback)
        old = list(map(Fraction, state.probabilities[-1]))
        state = replay_adaptive_coverage(request, tuple(history))
        current = list(map(Fraction, state.probabilities[-1]))
        assert sum(current) == 1
        assert min(current) >= Fraction(request.exploration_ppm, 1_000_000 * 3)
        assert max(abs(a - b) for a, b in zip(old, current, strict=True)) <= Fraction(1, 1_000_000)
        assert max(p.denominator for p in current) <= 3 * 10**12
    assert adaptive_coverage_from_json(state.to_json()) == state


def test_feedback_tree_provenance_does_not_enter_selection_arithmetic() -> None:
    initial = replay_adaptive_coverage(policy())
    counts = (("a", 5, 0), ("b", 5, 0))
    first = replay_adaptive_coverage(
        policy(), (SealedCoverageFeedback(initial.plan.identity, "a" * 64, counts),)
    )
    second = replay_adaptive_coverage(
        policy(), (SealedCoverageFeedback(initial.plan.identity, "b" * 64, counts),)
    )
    assert first.probabilities == second.probabilities
    assert first.plan == second.plan
    assert first.identity != second.identity


def test_saved_adaptive_state_binds_resume_and_policy_controls(tmp_path: Path) -> None:
    state = replay_adaptive_coverage(policy(2))
    assert g.run_adaptive_shard(state, 0, tmp_path).returncode == 0
    again = g.run_adaptive_shard(
        g.load_adaptive_coverage(tmp_path / "adaptive-coverage.json"), 0, tmp_path
    )
    assert again.returncode == 0
    assert again.summary is not None
    assert again.summary["generated"] == 0
    other = replay_adaptive_coverage(replace(policy(2), smoothing_ppm=250_000))
    assert other.plan == state.plan
    with pytest.raises(ValueError, match="different adaptive state"):
        advance_adaptive_coverage(other, tmp_path)
    with pytest.raises(ValueError, match="different adaptive"):
        g.run_adaptive_shard(other, 0, tmp_path)
    assert g.inspect_adaptive_coverage(state, tmp_path)["round"] == 0
