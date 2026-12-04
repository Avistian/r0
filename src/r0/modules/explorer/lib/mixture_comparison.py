"""Compare declared coverage allocations without executing either policy."""

from typing import Any

from r0.modules import generation as g
from r0.modules.explorer.lib.mixture_view import inspect_mixture_view


def compare_mixture_plans(before: str, after: str) -> dict[str, Any]:
    """Report quota displacement; identical keys do not imply identical sources."""
    views = [inspect_mixture_view(document) for document in (before, after)]
    plans = [g.coverage_plan_from_json(document) for document in (before, after)]
    allocations = [{item["key"]: item for item in view["planned"]["strata"]} for view in views]
    requests = [{item.key: item.request for item in plan.strata} for plan in plans]
    rows: list[dict[str, Any]] = []
    for key in sorted(allocations[0].keys() | allocations[1].keys()):
        left, right = (items.get(key) for items in allocations)
        counts = [item["count"] if item else 0 for item in (left, right)]
        shares = [count / plan.total for count, plan in zip(counts, plans, strict=True)]
        rows.append(
            {
                "stratum": key,
                "before_count": counts[0],
                "after_count": counts[1],
                "count_delta": counts[1] - counts[0],
                "before_share": shares[0],
                "after_share": shares[1],
                "share_delta": shares[1] - shares[0],
                "request_changed": key in requests[0]
                and key in requests[1]
                and requests[0][key] != requests[1][key],
                "presence": "retained" if left and right else "added" if right else "removed",
            }
        )
    return {
        "version": "explorer-mixture-plan-comparison-v1",
        "before": views[0],
        "after": views[1],
        "strata": rows,
        "reallocated_share": sum(max(0, row["share_delta"]) for row in rows),
        "meaning": "Declared quota changes only. No policy was installed and no tasks were "
        "generated, filtered or consumed. Shares use each plan's own total. A changed request "
        "under the same key can change the source even when its share is unchanged.",
        "before_plan_json": before,
        "after_plan_json": after,
    }
