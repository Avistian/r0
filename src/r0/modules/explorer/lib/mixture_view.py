"""Read-only plan, saved-campaign and checkpoint accounting with separate scopes."""

import json
from pathlib import Path
from typing import Any

from r0.modules import generation as g


def _count(value: int, denominator: int, basis: str) -> dict[str, Any]:
    return {
        "count": value,
        "denominator": denominator,
        "denominator_basis": basis,
        "fraction": value / denominator if denominator else None,
    }


def _unavailable(reason: str) -> dict[str, Any]:
    return {"available": False, "count": None, "reason": reason}


def _saved_counts(counts: dict[str, int]) -> dict[str, Any]:
    requested, committed = counts["requested"], counts["committed"]
    return {
        "admitted_unique": _count(counts["admitted_unique"], requested, "planned candidates"),
        "committed": _count(committed, requested, "planned candidates"),
        "accepted_by_source": _count(
            counts["accepted_by_source"], committed, "committed candidates"
        ),
        "exhausted_by_source": _count(
            counts["exhausted_by_source"], committed, "committed candidates"
        ),
        "unassessed": _count(
            counts["source_acceptance_unassessed"], committed, "committed candidates"
        ),
        "failed_unresolved": _count(counts["failed_unresolved"], requested, "planned candidates"),
        "pending": _count(counts["pending"], requested, "planned candidates"),
    }


def _online_counts(counts: dict[str, Any]) -> dict[str, Any]:
    acknowledged = counts["acknowledged"]
    return {
        "accepted_by_source": _count(
            counts["accepted_by_source"], acknowledged, "acknowledged rank candidates"
        ),
        "exhausted_by_source": _count(
            counts["exhausted_by_source"], acknowledged, "acknowledged rank candidates"
        ),
        "unassessed": _count(
            counts["source_acceptance_unassessed"], acknowledged, "acknowledged rank candidates"
        ),
        "checkpoint_recorded_consumed": _count(
            counts["trained"], acknowledged, "acknowledged rank candidates"
        ),
    }


def inspect_mixture_view(
    plan_document: str,
    *,
    campaign_directory: Path | None = None,
    online_state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Inspect an explicit plan; never generate, resume, acknowledge or change it.

    Saved reports inspect at most 4096 planned candidates in this UI. Checkpoint
    counts are structurally validated recorded claims, not proof of model updates.
    No live queue/cache measurement can be recovered from these public artifacts.
    """
    if type(plan_document) is not str or len(plan_document.encode()) > 8 * 1024**2:
        raise ValueError("mixture view requires a coverage plan JSON of at most 8 MiB")
    plan = g.coverage_plan_from_json(plan_document)
    if len(plan.strata) > 128:
        raise ValueError("mixture view supports at most 128 strata")
    planned = g.planned_coverage(plan)
    versions: list[dict[str, Any]] = []
    for stratum in sorted(plan.strata, key=lambda item: item.key):
        construction = stratum.request.construction
        controls: dict[str, Any] = (
            json.loads(construction.controls_json) if construction is not None else {}
        )
        versions.append(
            {
                "stratum": stratum.key,
                "recipe": getattr(stratum.request.recipe, "version", None),
                "sampling_profile": stratum.request.sampling.profile
                if stratum.request.sampling
                else None,
                "construction": controls.get("version"),
                "source_policy": controls.get("policy", {}).get("version"),
                "source_request": controls.get("request", {}).get("version"),
            }
        )
    view: dict[str, Any] = {
        "version": "explorer-mixture-accounting-v1",
        "plan_id": plan.identity,
        "plan_version": plan.version,
        "planned": {
            "available": True,
            "basis": "Declared candidate quotas; not generated proposals or accepted datasets.",
            "total": plan.total,
            "strata": [
                {**item, "share": _count(item["count"], plan.total, "planned candidates")}
                for item in planned["allocations"]
            ],
            "report": planned,
        },
        "declared_versions": versions,
        "saved_campaign": _unavailable("No saved campaign selected."),
        "online_checkpoint": _unavailable("No online coverage checkpoint supplied."),
        "queued": _unavailable(
            "Live prefetch and yielded-but-unacknowledged items are not retained in these reports."
        ),
        "cache": _unavailable("The inspected reports do not retain cache-hit counts."),
        "meaning": "Source acceptance is not scientific usefulness or downstream training benefit.",
        "scope": "Saved archives and rank checkpoints are separate; do not add their counts.",
    }
    if campaign_directory is not None:
        if not (campaign_directory / "coverage-plan.json").is_file():
            raise ValueError("saved campaign requires its retained coverage-plan.json manifest")
        if plan.total > 4096:
            raise ValueError("saved mixture inspection is limited to 4096 planned candidates")
        report = g.inspect_coverage(plan, campaign_directory)
        totals = report["totals"]
        view["saved_campaign"] = {
            "available": True,
            "status": report["status"],
            "snapshot": report["snapshot"],
            "counts": _saved_counts(totals),
            "strata": [
                {"stratum": key, "counts": _saved_counts(counts)}
                for key, counts in report["strata"].items()
            ],
            "attempts": {
                "recorded_source_attempts": totals["source_attempts"],
                "recorded_source_rejected_attempts": totals["source_rejected_attempts"],
                "source_rejection_rate": _count(
                    totals["source_rejected_attempts"],
                    totals["source_attempts"],
                    "retained assessed source attempts",
                ),
                "runner_admission_events": totals["admission_events"],
                "runner_repeat_admissions": totals["admission_events"] - totals["admitted_unique"],
                "recorded_failure_events": totals["recorded_failure_events"],
                "failed_then_committed": totals["failed_then_committed"],
            },
            "consumed": _unavailable("Saved archives do not record model consumption."),
            "report": report,
        }
    if online_state is not None:
        state = g.OnlineCoverageState.from_dict(online_state)
        # Constructing and closing this public stream validates plan and prefix
        # without calling next(), launching workers, or acknowledging an item.
        with g.OnlineCoverageStream(
            plan, rank=state.rank, world_size=state.world_size, state=state
        ) as stream:
            checkpoint = stream.state_dict()
        fields = (
            "trained",
            "accepted_by_source",
            "exhausted_by_source",
            "source_acceptance_unassessed",
        )
        counts = {key: sum(item[key] for item in checkpoint["strata"]) for key in fields}
        counts["acknowledged"] = state.acknowledged
        prefix = sum(item["scheduled"] for item in checkpoint["strata"])
        rank_total = max(0, (plan.total - 1 - state.rank) // state.world_size + 1)
        view["online_checkpoint"] = {
            "available": True,
            "rank": state.rank,
            "world_size": state.world_size,
            "schedule_version": state.version,
            "basis": "Checkpoint-recorded consumption; model updates not externally verified.",
            "acknowledged": _count(
                state.acknowledged, rank_total, "this rank's planned candidates"
            ),
            "scheduled_prefix": _count(
                prefix, plan.total, "global planned positions including other ranks"
            ),
            "counts": _online_counts(counts),
            "strata": [
                {"stratum": item["key"], "counts": _online_counts(item)}
                for item in checkpoint["strata"]
            ],
            "checkpoint": checkpoint,
        }
    return view
