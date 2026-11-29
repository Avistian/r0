"""Replayable coverage-deficit adaptation from sealed synthetic generation rounds."""

import hashlib
import json
from dataclasses import asdict, dataclass, replace
from fractions import Fraction
from pathlib import Path
from typing import Any, cast

from r0.modules.generation.lib.cost_allocation import coverage_weight_shares
from r0.modules.generation.lib.coverage import CoveragePlan, coverage_plan_from_json
from r0.modules.generation.lib.coverage_replacements import seal_coverage

_PPM = 1_000_000
_MAX_DOCUMENT = 64 * 1024**2


@dataclass(frozen=True, slots=True)
class AdaptiveCoveragePolicy:
    """One terminal batch per update; rates are exact parts per million.

    This r0 candidate corrects accepted-coverage deficits, not model difficulty.
    Exploration mixes with uniform task probabilities before smoothing. The
    step cap bounds absolute probability changes, not relative odds changes.
    """

    template: CoveragePlan
    exploration_ppm: int = 100_000
    smoothing_ppm: int = 500_000
    max_step_ppm: int = 100_000
    max_updates: int = 32
    max_proposals: int = 100_000_000

    def __post_init__(self) -> None:
        if type(self.template) is not CoveragePlan or not self.template.require_fresh:
            raise ValueError("adaptive coverage requires an independent-source coverage template")
        if any(
            type(value) is not int or not 1 <= value <= _PPM
            for value in (self.exploration_ppm, self.smoothing_ppm, self.max_step_ppm)
        ):
            raise ValueError("adaptive rates must be positive integer parts per million")
        if type(self.max_updates) is not int or not 1 <= self.max_updates <= 128:
            raise ValueError("adaptive update cap must be in 1..128")
        if (
            type(self.max_proposals) is not int
            or not self.template.total <= self.max_proposals <= 100_000_000
            or self.template.start + self.max_proposals > 2**63
        ):
            raise ValueError(
                "adaptive proposal cap must cover the initial round and be at most 100M"
            )
        coverage_weight_shares(self.template)

    def to_dict(self) -> dict[str, Any]:
        return {
            "template": json.loads(self.template.to_json()),
            "exploration_ppm": self.exploration_ppm,
            "smoothing_ppm": self.smoothing_ppm,
            "max_step_ppm": self.max_step_ppm,
            "max_updates": self.max_updates,
            "max_proposals": self.max_proposals,
        }


@dataclass(frozen=True, slots=True)
class SealedCoverageFeedback:
    """Retained summary, bound to a sealed local output by its tree hash.

    Deserialization proves arithmetic replay, not authenticity of missing source
    files. advance_adaptive_coverage obtains these counts from seal_coverage.
    """

    plan_id: str
    tree_sha256: str
    counts: tuple[tuple[str, int, int], ...]  # key, committed, terminal unresolved failures

    def __post_init__(self) -> None:
        if any(
            type(value) is not str
            or len(value) != 64
            or any(c not in "0123456789abcdef" for c in value)
            for value in (self.plan_id, self.tree_sha256)
        ):
            raise ValueError("adaptive feedback requires plan and tree SHA256 identities")
        if type(self.counts) is not tuple or not 1 <= len(self.counts) <= 4096:
            raise ValueError("adaptive feedback requires bounded stratum counts")
        for item in self.counts:
            if (
                type(item) is not tuple
                or len(item) != 3
                or type(item[0]) is not str
                or not 1 <= len(item[0]) <= 96
                or any(type(n) is not int or not 0 <= n <= 100_000_000 for n in item[1:])
            ):
                raise ValueError("invalid adaptive feedback counts")
        if len({item[0] for item in self.counts}) != len(self.counts):
            raise ValueError("duplicate adaptive feedback stratum")


def _explore(values: list[Fraction], rate: int) -> list[Fraction]:
    exploration = Fraction(rate, _PPM)
    return [(1 - exploration) * value + exploration / len(values) for value in values]


def _quantize(probabilities: list[Fraction]) -> list[Fraction]:
    """Bound arithmetic across 128 updates on a deterministic probability lattice.

    The lattice contains every configured exploration floor and step boundary.
    Rounding by largest remainder therefore preserves both; ties use sorted keys.
    """
    denominator = _PPM * _PPM * len(probabilities)
    scaled = [p * denominator for p in probabilities]
    counts = [int(p) for p in scaled]
    for index in sorted(range(len(counts)), key=lambda i: (-(scaled[i] - counts[i]), i))[
        : denominator - sum(counts)
    ]:
        counts[index] += 1
    return [Fraction(count, denominator) for count in counts]


def _quota_plan(template: CoveragePlan, probabilities: list[Fraction], index: int) -> CoveragePlan:
    ordered = sorted(template.strata, key=lambda s: s.key)
    residual = template.total - sum(s.minimum for s in ordered)
    quotas = [residual * p for p in probabilities]
    counts = [s.minimum + int(q) for s, q in zip(ordered, quotas, strict=True)]
    for i in sorted(
        range(len(ordered)), key=lambda i: (-(quotas[i] - int(quotas[i])), ordered[i].key)
    )[: template.total - sum(counts)]:
        counts[i] += 1
    return replace(
        template,
        strata=tuple(replace(s, minimum=n, weight=0) for s, n in zip(ordered, counts, strict=True)),
        start=template.start + index * template.total,
        hierarchy=None,
        version="coverage-plan-v3" if template.shard_sizes else "coverage-plan-v1",
    )


@dataclass(frozen=True, slots=True)
class AdaptiveCoverageState:
    policy: AdaptiveCoveragePolicy
    feedback: tuple[SealedCoverageFeedback, ...]
    probabilities: tuple[tuple[str, ...], ...]
    cumulative_committed: tuple[tuple[str, int], ...]
    plan: CoveragePlan

    def to_json(self) -> str:
        return json.dumps(
            {
                "version": "adaptive-coverage-deficit-v1",
                "policy": self.policy.to_dict(),
                "feedback": [asdict(item) for item in self.feedback],
                "probabilities": self.probabilities,
                "probability_keys": sorted(s.key for s in self.policy.template.strata),
                "cumulative_committed": self.cumulative_committed,
                "plan": json.loads(self.plan.to_json()),
                "signal": "sealed-synthetic-accepted-coverage",
                "training_consumption": "NOT_MEASURED",
                "downstream_benefit": "NOT_MEASURED",
            },
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )

    @property
    def identity(self) -> str:
        return hashlib.sha256(self.to_json().encode()).hexdigest()


def replay_adaptive_coverage(
    policy: AdaptiveCoveragePolicy, feedback: tuple[SealedCoverageFeedback, ...] = ()
) -> AdaptiveCoverageState:
    """Replay arithmetic from retained feedback; does not authenticate source archives."""
    if type(policy) is not AdaptiveCoveragePolicy or type(feedback) is not tuple:
        raise ValueError("adaptive replay requires frozen policy and feedback tuple")
    if len(feedback) > policy.max_updates:
        raise ValueError("adaptive update cap exceeded")
    if (len(feedback) + 1) * policy.template.total > policy.max_proposals:
        raise ValueError("adaptive proposal cap exceeded")
    keys = sorted(s.key for s in policy.template.strata)
    shares = coverage_weight_shares(policy.template)
    target = [shares[key] for key in keys]
    probabilities = _quantize(_explore(target, policy.exploration_ppm))
    history = [tuple(map(str, probabilities))]
    cumulative = [0] * len(keys)
    plan = _quota_plan(policy.template, probabilities, 0)
    for index, item in enumerate(feedback):
        if type(item) is not SealedCoverageFeedback or item.plan_id != plan.identity:
            raise ValueError("adaptive feedback does not belong to the preceding round")
        counts = {key: (accepted, failed) for key, accepted, failed in item.counts}
        if set(counts) != set(keys) or any(sum(counts[s.key]) != s.minimum for s in plan.strata):
            raise ValueError("adaptive feedback must account for every terminal proposal")
        cumulative = [c + counts[key][0] for key, c in zip(keys, cumulative, strict=True)]
        horizon = sum(cumulative) + policy.template.total
        deficit = [
            max(t * horizon - c, Fraction(0)) for t, c in zip(target, cumulative, strict=True)
        ]
        desired = _explore([d / sum(deficit) for d in deficit], policy.exploration_ppm)
        rate = Fraction(policy.smoothing_ppm, _PPM)
        delta = [rate * (q - p) for p, q in zip(probabilities, desired, strict=True)]
        largest = max(map(abs, delta))
        cap = Fraction(policy.max_step_ppm, _PPM)
        scale = min(Fraction(1), cap / largest) if largest else Fraction(1)
        probabilities = _quantize(
            [p + scale * d for p, d in zip(probabilities, delta, strict=True)]
        )
        history.append(tuple(map(str, probabilities)))
        plan = _quota_plan(policy.template, probabilities, index + 1)
    result = AdaptiveCoverageState(
        policy, feedback, tuple(history), tuple(zip(keys, cumulative, strict=True)), plan
    )
    if len(result.to_json().encode()) > _MAX_DOCUMENT:
        raise ValueError("adaptive state exceeds 64 MiB")
    return result


def advance_adaptive_coverage(state: AdaptiveCoverageState, out: Path) -> AdaptiveCoverageState:
    """Seal the finished round and derive the next; never inspects learner/query labels."""
    state = adaptive_coverage_from_json(state.to_json())
    # Check caps before sealing; a rejected update must not close an active run.
    if len(state.feedback) >= state.policy.max_updates:
        raise ValueError("adaptive update cap exceeded")
    if (len(state.feedback) + 2) * state.policy.template.total > state.policy.max_proposals:
        raise ValueError("adaptive proposal cap exceeded")
    saved = out / "adaptive-coverage.json"
    if saved.exists():
        with saved.open("rb") as source:
            data = source.read(_MAX_DOCUMENT + 1)
        if (
            len(data) > _MAX_DOCUMENT
            or adaptive_coverage_from_json(data.decode()).to_json() != state.to_json()
        ):
            raise ValueError("output belongs to a different adaptive state")
    seal = seal_coverage(state.plan, out)
    buckets = seal["report"]["strata"]
    item = SealedCoverageFeedback(
        state.plan.identity,
        seal["tree_sha256"],
        tuple(
            (key, buckets[key]["committed"], buckets[key]["failed_unresolved"])
            for key in sorted(buckets)
        ),
    )
    return replay_adaptive_coverage(state.policy, (*state.feedback, item))


def adaptive_coverage_from_json(document: str) -> AdaptiveCoverageState:
    if type(document) is not str or len(document.encode()) > _MAX_DOCUMENT:
        raise ValueError("adaptive state requires bounded JSON")
    raw = json.loads(document)
    if type(raw) is not dict:
        raise ValueError("adaptive state must be an object")
    data = cast(dict[str, Any], raw)
    if data.get("version") != "adaptive-coverage-deficit-v1":
        raise ValueError("unknown adaptive state version")
    try:
        options = dict(data["policy"])
        options["template"] = coverage_plan_from_json(json.dumps(options["template"]))
        policy = AdaptiveCoveragePolicy(**options)
        observations = data["feedback"]
        if type(observations) is not list or len(cast(list[Any], observations)) > 128:
            raise ValueError("adaptive feedback must be a bounded array")
        feedback = tuple(
            SealedCoverageFeedback(
                item["plan_id"], item["tree_sha256"], tuple(tuple(c) for c in item["counts"])
            )
            for item in cast(list[Any], observations)
        )
        result = replay_adaptive_coverage(policy, feedback)
    except (KeyError, TypeError) as error:
        raise ValueError("invalid adaptive state fields") from error
    if result.to_json() != json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False):
        raise ValueError("adaptive state differs from complete replay")
    return result


def verify_adaptive_feedback(state: AdaptiveCoverageState, outputs: tuple[Path, ...]) -> None:
    """Recheck every retained feedback item against its original sealed directory.

    JSON replay alone cannot authenticate counters. This explicit source check
    requires all prior local outputs, and never seals an unsealed directory.
    """
    state = adaptive_coverage_from_json(state.to_json())
    if type(outputs) is not tuple or len(outputs) != len(state.feedback):
        raise ValueError("feedback verification requires every prior round directory")
    for index, (expected, out) in enumerate(zip(state.feedback, outputs, strict=True)):
        if not (out / "coverage-seal.json").is_file():
            raise ValueError("feedback verification requires already sealed output")
        previous = replay_adaptive_coverage(state.policy, state.feedback[:index])
        actual = advance_adaptive_coverage(previous, out).feedback[-1]
        if actual != expected:
            raise ValueError("adaptive feedback differs from sealed source output")
