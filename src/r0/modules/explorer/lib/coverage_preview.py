"""Select an explorer candidate with the actual online coverage schedule."""

import json
from dataclasses import asdict, replace
from typing import Any

from r0.modules.generation import coverage_allocations, coverage_plan_from_json
from r0.modules.generation.lib.online_coverage_schedule import CoverageSchedule
from r0.modules.generation.lib.online_coverage_state import (
    OnlineCoverageState,
    OnlineCoverageStratumState,
)

_MAX_PREVIEW_POSITION = 100_000


def preview_coverage_request(
    document: dict[str, Any],
    *,
    position: int,
    seed: int | None = None,
    device: str = "cpu",
    max_seconds: float = 60,
    max_bytes: int = 256 * 1024**2,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return one request and its planned-selection receipt without consuming it.

    Position is the zero-based online schedule position, not a source task ID.
    Configured stratum seeds are retained unless an explicit seed is supplied;
    that override creates a new, identified plan. Exact quotas and the existing
    midpoint schedule remain unchanged. No preceding datasets are generated.
    """
    if type(position) is not int or not 0 <= position < _MAX_PREVIEW_POSITION:
        raise ValueError("coverage preview position must be within the first 100000 positions")
    plan = coverage_plan_from_json(json.dumps(document, allow_nan=False))
    original_id = plan.identity
    if position >= plan.total:
        raise ValueError("coverage preview position lies outside the finite plan")
    if seed is not None:
        plan = replace(
            plan,
            strata=tuple(replace(s, request=replace(s.request, seed=seed)) for s in plan.strata),
        )
    allocations = coverage_allocations(plan)
    state = OnlineCoverageState(
        plan.identity, tuple(OnlineCoverageStratumState(a.key) for a in allocations)
    )
    schedule = CoverageSchedule(allocations, state)
    # The scheduler skips other ranks without generating their tasks. Choosing
    # rank=position and world_size=total selects exactly this global position.
    ticket = schedule.next_for_rank(position, plan.total)
    if ticket is None:
        raise ValueError("coverage preview could not locate its finite schedule position")
    stratum = next(s for s in plan.strata if s.key == ticket.stratum)
    request = replace(
        stratum.request,
        start=ticket.task_id,
        count=1,
        device=device,
        max_seconds=max_seconds,
        max_bytes=max_bytes,
    )
    receipt: dict[str, Any] = {
        "version": "explorer-coverage-preview-v1",
        "original_plan_id": original_id,
        "effective_plan_id": plan.identity,
        "selection_law": state.version,
        "selection_note": "Exact finite quotas and midpoint interleaving; not iid weights.",
        "position": ticket.position,
        "stratum": ticket.stratum,
        "task_id": ticket.task_id,
        "source_seed": request.seed,
        "seed_override": seed,
        "planned_total": plan.total,
        "allocations": [asdict(allocation) for allocation in allocations],
        "planned_prefix": dict(zip((a.key for a in allocations), ticket.prefix, strict=True)),
        "counts_scope": "Planned candidate positions; not generated, accepted or consumed counts.",
        "accepted_by_source": None,
        "training_consumed": 0,
    }
    return asdict(request), receipt
