"""Replayable generator-side signal candidates, distinct from trainer feedback."""

import json
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal, cast

from r0.modules.generation.lib.adaptive_coverage import (
    AdaptiveCoveragePolicy,
    _explore,  # pyright: ignore[reportPrivateUsage]  # Preserve v1 arithmetic.
    _quantize,  # pyright: ignore[reportPrivateUsage]  # Preserve v1 arithmetic.
    _quota_plan,  # pyright: ignore[reportPrivateUsage]  # Preserve v1 arithmetic.
)
from r0.modules.generation.lib.cost_allocation import coverage_weight_shares
from r0.modules.generation.lib.coverage import (
    CoveragePlan,
    coverage_allocations,
    coverage_plan_from_json,
)
from r0.modules.generation.lib.measured_feedback import (
    canonical,
    collect_synthetic_feedback,
    digest,
    verify_synthetic_feedback,
)
from r0.modules.generation.lib.synthetic_probes import (
    DEFAULT_PROBE_PROTOCOL,
    SyntheticProbeProtocol,
)


@dataclass(frozen=True, slots=True)
class AdaptiveSignalPolicy:
    controls: AdaptiveCoveragePolicy
    coverage_basis: Literal["committed", "source_accepted"] = "source_accepted"
    coverage_weight: int = 1
    difficulty_weight: int = 0
    complementarity_weight: int = 0
    measured_cost: bool = False

    def __post_init__(self) -> None:
        if (
            type(self.controls) is not AdaptiveCoveragePolicy
            or self.coverage_basis not in ("committed", "source_accepted")
            or type(self.measured_cost) is not bool
            or any(
                type(n) is not int or not 0 <= n <= 1_000_000
                for n in (self.coverage_weight, self.difficulty_weight, self.complementarity_weight)
            )
            or not self.coverage_weight + self.difficulty_weight + self.complementarity_weight
        ):
            raise ValueError("invalid adaptive synthetic signal policy")
        if any(s.minimum < 1 for s in self.controls.template.strata):
            raise ValueError(
                "adaptive pilot channels require a positive per-stratum sampling floor"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "controls": self.controls.to_dict(),
            "coverage_basis": self.coverage_basis,
            "coverage_weight": self.coverage_weight,
            "difficulty_weight": self.difficulty_weight,
            "complementarity_weight": self.complementarity_weight,
            "measured_cost": self.measured_cost,
        }


@dataclass(frozen=True, slots=True)
class AdaptiveSignalState:
    policy: AdaptiveSignalPolicy
    feedback_json: tuple[str, ...]
    probabilities: tuple[tuple[str, ...], ...]
    cumulative_coverage: tuple[tuple[str, int], ...]
    plan: CoveragePlan

    def to_json(self) -> str:
        return canonical(
            {
                "version": "adaptive-synthetic-signals-v2",
                "policy": self.policy.to_dict(),
                "feedback": [json.loads(item) for item in self.feedback_json],
                "probability_keys": sorted(s.key for s in self.policy.controls.template.strata),
                "probabilities": self.probabilities,
                "cumulative_coverage": self.cumulative_coverage,
                "plan": json.loads(self.plan.to_json()),
                "training_consumption": "NOT_MEASURED",
                "downstream_benefit": "NOT_MEASURED",
            }
        )

    @property
    def identity(self) -> str:
        return digest(json.loads(self.to_json()))


def _normalize(values: list[Fraction]) -> list[Fraction]:
    total = sum(values)
    # A channel with measured all-zero scores is uninformative, not missing.
    return [v / total for v in values] if total else [Fraction(1, len(values))] * len(values)


def _feedback_rows(value: dict[str, Any], plan: CoveragePlan) -> dict[str, dict[str, Any]]:
    if value.get("version") != "synthetic-feedback-v1" or value.get("plan_id") != plan.identity:
        raise ValueError("synthetic feedback does not belong to preceding round")
    for name in ("tree_sha256", "measurement_sha256"):
        token = value.get(name)
        if (
            type(token) is not str
            or len(token) != 64
            or any(c not in "0123456789abcdef" for c in token)
        ):
            raise ValueError("feedback needs source and measurement hash bindings")
    entries = value.get("strata")
    if type(entries) is not list or len(cast(list[Any], entries)) != len(plan.strata):
        raise ValueError("feedback must cover all strata")
    rows: dict[str, dict[str, Any]] = {}
    counts = {a.key: a.count for a in coverage_allocations(plan)}
    for entry in cast(list[Any], entries):
        if type(entry) is not dict:
            raise ValueError("feedback stratum must be an object")
        entry = cast(dict[str, Any], entry)
        if entry.get("key") not in counts or entry["key"] in rows:
            raise ValueError("feedback stratum keys differ")
        row = entry
        for name in (
            "attempted",
            "committed",
            "failed",
            "accepted_by_source",
            "exhausted_by_source",
            "source_acceptance_unassessed",
            "probe_available",
        ):
            n = row.get(name)
            if type(n) is not int or not 0 <= n <= counts[row["key"]]:
                raise ValueError("feedback counts must be bounded exact integers")
        if (
            row["attempted"] != counts[row["key"]]
            or row["committed"] + row["failed"] != row["attempted"]
            or row["accepted_by_source"]
            + row["exhausted_by_source"]
            + row["source_acceptance_unassessed"]
            != row["committed"]
            or row["probe_available"] > row["committed"] - row["exhausted_by_source"]
        ):
            raise ValueError("feedback terminal/source/probe counts disagree")
        for name in ("difficulty_ppm", "complementarity_ppm"):
            n = row.get(name)
            if n is not None and (type(n) is not int or not 0 <= n <= 1_000_000):
                raise ValueError("feedback proxy scores require bounded integer ppm")
            if (n is None) != (row["probe_available"] == 0):
                raise ValueError("feedback score availability differs from probe denominator")
        rows[row["key"]] = row
    return rows


def replay_adaptive_signals(
    policy: AdaptiveSignalPolicy, feedback_json: tuple[str, ...] = ()
) -> AdaptiveSignalState:
    """Replay arithmetic only; use verify_adaptive_signals for retained-source custody."""
    if type(policy) is not AdaptiveSignalPolicy or type(feedback_json) is not tuple:
        raise ValueError("adaptive signal replay requires policy and immutable feedback sequence")
    controls = policy.controls
    if (
        len(feedback_json) > controls.max_updates
        or (len(feedback_json) + 1) * controls.template.total > controls.max_proposals
    ):
        raise ValueError("adaptive signal round/proposal cap exceeded")
    if sum(len(item.encode()) for item in feedback_json) > 64 * 1024**2:
        raise ValueError("adaptive signal feedback exceeds 64 MiB")
    keys = sorted(s.key for s in controls.template.strata)
    shares = coverage_weight_shares(controls.template)
    target = [shares[k] for k in keys]
    p = _quantize(_explore(target, controls.exploration_ppm))
    history = [tuple(map(str, p))]
    cumulative = [0] * len(keys)
    plan = _quota_plan(controls.template, p, 0)
    normalized_feedback: list[str] = []
    for index, document in enumerate(feedback_json):
        value = json.loads(document)
        if type(value) is not dict:
            raise ValueError("feedback must be an object")
        value = cast(dict[str, Any], value)
        rows = _feedback_rows(value, plan)
        field = "committed" if policy.coverage_basis == "committed" else "accepted_by_source"
        cumulative = [c + rows[k][field] for k, c in zip(keys, cumulative, strict=True)]
        horizon = sum(cumulative) + controls.template.total
        channels: list[tuple[int, list[Fraction]]] = []
        if policy.coverage_weight:
            channels.append(
                (
                    policy.coverage_weight,
                    _normalize(
                        [
                            max(t * horizon - c, Fraction(0))
                            for t, c in zip(target, cumulative, strict=True)
                        ]
                    ),
                )
            )
        for weight, name in (
            (policy.difficulty_weight, "difficulty_ppm"),
            (policy.complementarity_weight, "complementarity_ppm"),
        ):
            if weight:
                if any(rows[k][name] is None for k in keys):
                    raise ValueError("required adaptive proxy channel is unavailable")
                channels.append((weight, _normalize([Fraction(rows[k][name]) for k in keys])))
        desired = [
            sum((weight * channel[j] for weight, channel in channels), Fraction(0))
            for j in range(len(keys))
        ]
        if policy.measured_cost:
            from r0.modules.generation.lib.measured_feedback import COST_BASIS

            if value.get("cost_basis") != COST_BASIS:
                raise ValueError("adaptive cost requires instrumented guarded wall-time basis")
            for j, key in enumerate(keys):
                n, d = rows[key].get("cost_ns"), rows[key].get("cost_denominator")
                if (
                    type(n) is not int
                    or not 0 < n <= 10**18
                    or type(d) is not int
                    or d != rows[key]["attempted"]
                    or d <= 0
                ):
                    raise ValueError("adaptive measured cost denominator is unavailable")
                desired[j] /= Fraction(n, d)
        desired = _explore(_normalize(desired), controls.exploration_ppm)
        delta = [
            Fraction(controls.smoothing_ppm, 1_000_000) * (q - old)
            for old, q in zip(p, desired, strict=True)
        ]
        largest = max(map(abs, delta))
        scale = (
            min(Fraction(1), Fraction(controls.max_step_ppm, 1_000_000) / largest)
            if largest
            else Fraction(1)
        )
        p = _quantize([old + scale * d for old, d in zip(p, delta, strict=True)])
        history.append(tuple(map(str, p)))
        normalized_feedback.append(canonical(value))
        plan = _quota_plan(controls.template, p, index + 1)
    state = AdaptiveSignalState(
        policy,
        tuple(normalized_feedback),
        tuple(history),
        tuple(zip(keys, cumulative, strict=True)),
        plan,
    )
    if len(state.to_json().encode()) > 64 * 1024**2:
        raise ValueError("adaptive signal state exceeds 64 MiB")
    return state


def adaptive_signals_from_json(document: str) -> AdaptiveSignalState:
    if type(document) is not str or len(document.encode()) > 64 * 1024**2:
        raise ValueError("adaptive signal state requires bounded JSON")
    try:
        raw = json.loads(document)
        options = dict(raw["policy"])
        controls = dict(options["controls"])
        controls["template"] = coverage_plan_from_json(canonical(controls["template"]))
        options["controls"] = AdaptiveCoveragePolicy(**controls)
        state = replay_adaptive_signals(
            AdaptiveSignalPolicy(**options), tuple(canonical(item) for item in raw["feedback"])
        )
        if canonical(raw) != state.to_json():
            raise ValueError("adaptive signal state differs from arithmetic replay")
        return state
    except (KeyError, TypeError) as error:
        raise ValueError("invalid adaptive signal state fields") from error


def advance_adaptive_signals(
    state: AdaptiveSignalState,
    out: Path,
    receipt_path: Path,
    protocol: SyntheticProbeProtocol = DEFAULT_PROBE_PROTOCOL,
) -> AdaptiveSignalState:
    state = adaptive_signals_from_json(state.to_json())
    if (
        len(state.feedback_json) >= state.policy.controls.max_updates
        or (len(state.feedback_json) + 2) * state.plan.total > state.policy.controls.max_proposals
    ):
        raise ValueError("adaptive signal round/proposal cap exceeded")
    feedback = collect_synthetic_feedback(state.plan, out, receipt_path, protocol)
    return replay_adaptive_signals(state.policy, (*state.feedback_json, canonical(feedback)))


def verify_adaptive_signals(
    state: AdaptiveSignalState, sources: tuple[tuple[Path, Path], ...]
) -> None:
    state = adaptive_signals_from_json(state.to_json())
    if len(sources) != len(state.feedback_json):
        raise ValueError("every adaptive feedback round needs its retained source and receipt")
    for index, ((out, receipt), document) in enumerate(
        zip(sources, state.feedback_json, strict=True)
    ):
        previous = replay_adaptive_signals(state.policy, state.feedback_json[:index])
        verify_synthetic_feedback(json.loads(document), previous.plan, out, receipt)
