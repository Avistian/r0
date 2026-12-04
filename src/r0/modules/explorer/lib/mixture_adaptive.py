"""Read-only arithmetic replay and optional authentication of retained policy rounds."""

import json
from fractions import Fraction
from pathlib import Path
from typing import Any, cast

from r0.modules import generation as g
from r0.modules.explorer.lib.mixture_comparison import compare_mixture_plans
from r0.modules.explorer.lib.saved import inside


def _sources(root: Path, paths: Any, rounds: int) -> tuple[Path, ...]:
    if type(paths) is not list or len(cast(list[Any], paths)) != rounds:
        raise ValueError("adaptive verification requires every prior round directory")
    sources: list[Path] = []
    files = size = entries = 0
    for item in cast(list[Any], paths):
        if type(item) is not str or not item or Path(item).is_absolute():
            raise ValueError("adaptive source paths must be relative output directories")
        source = inside(root, root / item)
        if not source.is_dir():
            raise ValueError("adaptive source directory does not exist")
        for required in ("coverage-seal.json", ".coverage.lock"):
            path = source / required
            if path.is_symlink() or not path.is_file():
                raise ValueError("adaptive verification requires an existing seal and lock")
        for path in source.rglob("*"):
            entries += 1
            if entries > 8192:
                raise ValueError("adaptive source verification exceeds 8192 filesystem entries")
            if path.is_symlink():
                raise ValueError("adaptive source artifacts cannot be symbolic links")
            inside(root, path)
            if path.is_file():
                files += 1
                size += path.stat().st_size
                if files > 4096 or size > 64 * 1024**2:
                    raise ValueError("adaptive source verification exceeds 4096 files or 64 MiB")
        sources.append(source)
    return tuple(sources)


def inspect_adaptive_history(output_dir: Path, data: dict[str, Any]) -> dict[str, Any]:
    document = data.get("adaptive_state_json")
    if type(document) is not str or len(document.encode()) > 8 * 1024**2:
        raise ValueError("adaptive history requires state JSON of at most 8 MiB")
    value = json.loads(document)
    if type(value) is not dict:
        raise ValueError("adaptive history requires a complete retained state")
    raw = cast(dict[str, Any], value)
    try:
        feedback = raw["feedback"]
        strata = raw["policy"]["template"]["strata"]
        if (
            type(feedback) is not list
            or len(cast(list[Any], feedback)) > 16
            or type(strata) is not list
            or not 1 <= len(cast(list[Any], strata)) <= 128
        ):
            raise ValueError("adaptive history supports at most 16 updates and 128 strata")
    except (KeyError, TypeError) as error:
        raise ValueError("adaptive history requires a complete retained state") from error
    state = g.adaptive_coverage_from_json(document)
    evidence: dict[str, Any] = {
        "status": "arithmetic_only",
        "verified_rounds": 0,
        "meaning": "Complete arithmetic replay only. Retained counters are not authenticated "
        "without every sealed source directory.",
    }
    if "adaptive_source_paths" in data:
        sources = _sources(output_dir.resolve(), data["adaptive_source_paths"], len(state.feedback))
        g.verify_adaptive_feedback(state, sources)
        evidence = {
            "status": "verified_sealed_sources" if sources else "arithmetic_only",
            "verified_rounds": len(sources),
            "meaning": "All retained feedback was checked against its already sealed local source "
            "artifacts. This does not establish source quality or training consumption.",
            "source_paths": data["adaptive_source_paths"],
        }
    keys = sorted(s.key for s in state.policy.template.strata)
    previous = g.replay_adaptive_coverage(state.policy)
    rounds: list[dict[str, Any]] = []
    updates: list[dict[str, Any]] = []
    feedback: list[dict[str, Any]] = []
    for index in range(len(state.feedback) + 1):
        current = g.replay_adaptive_coverage(state.policy, state.feedback[:index])
        quotas = {s.key: s.minimum for s in current.plan.strata}
        rounds.append(
            {
                "round": index,
                "plan_id": current.plan.identity,
                "start": current.plan.start,
                "total": current.plan.total,
                "quotas": [{"stratum": key, "count": quotas[key]} for key in keys],
            }
        )
        if index:
            comparison = compare_mixture_plans(previous.plan.to_json(), current.plan.to_json())
            deltas = [
                str(Fraction(b) - Fraction(a))
                for a, b in zip(
                    state.probabilities[index - 1], state.probabilities[index], strict=True
                )
            ]
            updates.append(
                {
                    "round": index,
                    "before_plan_id": previous.plan.identity,
                    "after_plan_id": current.plan.identity,
                    "probability_deltas": deltas,
                    "strata": comparison["strata"],
                    "reallocated_share": comparison["reallocated_share"],
                }
            )
            item = state.feedback[index - 1]
            feedback.append(
                {
                    "round": index - 1,
                    "plan_id": item.plan_id,
                    "tree_sha256": item.tree_sha256,
                    "counts": [
                        {
                            "stratum": key,
                            "committed": committed,
                            "terminal_failed": failed,
                            "terminal_proposals": committed + failed,
                        }
                        for key, committed, failed in item.counts
                    ],
                }
            )
        previous = current
    view = {
        "version": "explorer-adaptive-history-v1",
        "state_id": state.identity,
        "evidence": evidence,
        "probability_keys": keys,
        "probabilities": state.probabilities,
        "rounds": rounds,
        "updates": updates,
        "feedback": feedback,
        "cumulative_committed": state.cumulative_committed,
        "policy": {
            key: value for key, value in state.policy.to_dict().items() if key != "template"
        },
        "state_json": document,
        "current_plan_json": state.plan.to_json(),
        "meaning": "Retained committed-artifact deficit updates, not learner feedback. "
        "Probabilities allocate residual quota after minima; realized quota shares may differ. "
        "Committed artifacts are not source acceptance or training consumption. "
        "No policy was installed, advanced or generated.",
        "source_acceptance": "NOT_MEASURED",
        "consumption": "NOT_MEASURED",
        "queued": "NOT_MEASURED",
        "cache": "NOT_MEASURED",
        "training_benefit": "NOT_MEASURED",
    }
    exact = json.dumps(view, sort_keys=True, allow_nan=False)
    if len(exact.encode()) > 16 * 1024**2:
        raise ValueError("adaptive history report exceeds 16 MiB")
    browser = json.loads(exact, parse_int=lambda s: str(s) if abs(int(s)) > 2**53 - 1 else int(s))
    return {"mixture_adaptive": browser, "mixture_adaptive_json": exact}
