"""Bind adaptive state custody to guarded coverage output and resume."""

import fcntl
import json
from pathlib import Path
from typing import Any

from r0.modules.generation.lib.adaptive_coverage import (
    AdaptiveCoverageState,
    adaptive_coverage_from_json,
)
from r0.modules.generation.lib.coverage import (
    coverage_shard,
    run_coverage_shard,
)
from r0.modules.generation.lib.coverage_report import inspect_coverage
from r0.modules.generation.lib.groups import write_record
from r0.modules.generation.lib.job import JobResult
from r0.modules.generation.lib.manifest_identity import same_manifest_document


def load_adaptive_coverage(path: Path) -> AdaptiveCoverageState:
    with path.open("rb") as source:
        data = source.read(64 * 1024**2 + 1)
    if len(data) > 64 * 1024**2:
        raise ValueError("adaptive coverage exceeds 64 MiB")
    return adaptive_coverage_from_json(data.decode("utf-8"))


def _check(record: AdaptiveCoverageState, out: Path) -> None:
    path = out / "adaptive-coverage.json"
    if not path.exists():
        if (out / "coverage-plan.json").exists() or (out / "shards").exists():
            raise ValueError("refusing unbound adaptive coverage output")
        return
    if path.stat().st_size > 64 * 1024**2:
        raise ValueError("output belongs to a different adaptive coverage receipt")
    if not same_manifest_document(path.read_text(), record.to_json()):
        raise ValueError("output belongs to a different adaptive coverage receipt")


def run_adaptive_shard(
    record: AdaptiveCoverageState,
    index: int,
    out: Path,
    *,
    workers: int = 1,
    retry_failed: bool = False,
) -> JobResult:
    record = adaptive_coverage_from_json(record.to_json())
    coverage_shard(record.plan, index)
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".adaptive-coverage.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _check(record, out)
        path = out / "adaptive-coverage.json"
        if not path.exists():
            write_record(path, json.loads(record.to_json()))
    return run_coverage_shard(record.plan, index, out, workers=workers, retry_failed=retry_failed)


def inspect_adaptive_coverage(record: AdaptiveCoverageState, out: Path) -> dict[str, Any]:
    record = adaptive_coverage_from_json(record.to_json())
    _check(record, out)
    return {
        "adaptive_state_id": record.identity,
        "round": len(record.feedback),
        "probability_keys": sorted(s.key for s in record.policy.template.strata),
        "residual_probability_history": record.probabilities,
        "cumulative_committed_before_round": dict(record.cumulative_committed),
        "coverage": inspect_coverage(record.plan, out),
        "signal": "sealed-synthetic-accepted-coverage",
        "training_consumption": "NOT_MEASURED",
        "downstream_benefit": "NOT_MEASURED",
    }


def _publish_state(state: AdaptiveCoverageState, out: Path) -> None:
    """Caller holds the destination lock."""
    if out.exists():
        if load_adaptive_coverage(out).to_json() != state.to_json():
            raise ValueError("refusing to overwrite a different adaptive state")
    else:
        write_record(out, json.loads(state.to_json()))


def write_adaptive_coverage(config: Path, out: Path) -> AdaptiveCoverageState:
    """Create initial state from an explicit bounded policy request."""
    from typing import cast

    from r0.modules.generation.lib.adaptive_coverage import (
        AdaptiveCoveragePolicy,
        replay_adaptive_coverage,
    )
    from r0.modules.generation.lib.coverage import coverage_plan_from_json

    with config.open("rb") as source:
        data = source.read(16 * 1024**2 + 1)
    if len(data) > 16 * 1024**2:
        raise ValueError("adaptive request exceeds 16 MiB")
    raw = json.loads(data)
    if type(raw) is not dict:
        raise ValueError("adaptive request must be an object")
    request = cast(dict[str, Any], raw)
    if set(request) != {"version", "policy"} or request["version"] != "adaptive-request-v1":
        raise ValueError("adaptive request version or fields differ")
    options = request["policy"]
    if type(options) is not dict or set(cast(dict[str, Any], options)) != {
        "template",
        "exploration_ppm",
        "smoothing_ppm",
        "max_step_ppm",
        "max_updates",
        "max_proposals",
    }:
        raise ValueError("adaptive policy fields differ")
    options = dict(cast(dict[str, Any], options))
    options["template"] = coverage_plan_from_json(json.dumps(options["template"]))
    state = replay_adaptive_coverage(AdaptiveCoveragePolicy(**options))
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.with_name(out.name + ".lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _publish_state(state, out)
    return state


def write_next_adaptive_coverage(config: Path, source: Path, out: Path) -> AdaptiveCoverageState:
    """Seal a terminal round and atomically publish its successor state.

    If publication is interrupted after sealing, repeat the same command. Keep
    successor files outside the sealed directory, whose bytes must not change.
    """
    from r0.modules.generation.lib.adaptive_coverage import advance_adaptive_coverage

    if out.resolve().is_relative_to(source.resolve()):
        raise ValueError("next adaptive state must be outside the source round directory")
    if out.resolve() == config.resolve():
        raise ValueError("next adaptive state must preserve its predecessor file")
    previous = load_adaptive_coverage(config)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.with_name(out.name + ".lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if out.exists():
            candidate = load_adaptive_coverage(out)
            if (
                candidate.policy != previous.policy
                or len(candidate.feedback) != len(previous.feedback) + 1
                or candidate.feedback[:-1] != previous.feedback
            ):
                raise ValueError("refusing to overwrite a different adaptive successor")
        state = advance_adaptive_coverage(previous, source)
        _publish_state(state, out)
    return state
