"""Optional campaign accounting transport; all file reads stay in the output root."""

import json
from pathlib import Path
from typing import Any

from r0.modules.explorer.lib.mixture_view import inspect_mixture_view
from r0.modules.explorer.lib.saved import inside


def mixture_action(output_dir: Path, data: dict[str, Any]) -> dict[str, Any]:
    if "adaptive_state_json" in data:
        from r0.modules.explorer.lib.mixture_adaptive import inspect_adaptive_history

        return inspect_adaptive_history(output_dir, data)
    plan_json = data.get("plan_json")
    if type(plan_json) is not str:
        raise ValueError("mixture accounting requires plan_json text")
    path = data.get("campaign_path")
    if path is not None and type(path) is not str:
        raise ValueError("campaign path must be a relative path inside the output directory")
    root = output_dir.resolve()
    campaign = None
    if path:
        if Path(path).is_absolute():
            raise ValueError("campaign path must be relative to the output directory")
        campaign = inside(root, root / path)
    view = inspect_mixture_view(
        plan_json, campaign_directory=campaign, online_state=data.get("online_state")
    )
    document = json.dumps(view, sort_keys=True, allow_nan=False)
    # Counts are bounded; global task starts can still exceed JS integer precision.
    browser = json.loads(
        document, parse_int=lambda value: str(value) if abs(int(value)) > 2**53 - 1 else int(value)
    )
    result = {"mixture_view": browser, "mixture_view_json": document}
    if "comparison_plan_json" in data:
        from r0.modules.explorer.lib.mixture_comparison import compare_mixture_plans

        comparison = compare_mixture_plans(plan_json, data["comparison_plan_json"])
        exact = json.dumps(comparison, sort_keys=True, allow_nan=False)
        result.update(
            mixture_comparison=json.loads(
                exact,
                parse_int=lambda value: str(value) if abs(int(value)) > 2**53 - 1 else int(value),
            ),
            mixture_comparison_json=exact,
        )
    return result
