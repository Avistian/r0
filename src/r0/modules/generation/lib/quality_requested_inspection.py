"""Request-bound quality diagnostics from retained sources and frozen filter evidence."""

import hashlib
import json
from collections.abc import Sequence
from dataclasses import asdict
from typing import Any

from r0.modules import priors as p
from r0.modules.generation.lib.quality_diagnostic_summary import context_distributions
from r0.modules.generation.lib.quality_retry import (
    canonical,
    effective_source,
    quality_output,
    quality_record_matches,
)
from r0.modules.generation.lib.quality_sources import replay_quality_source
from r0.modules.generation.lib.requests import RunRequest


def explain_quality_requested_task(
    request: RunRequest, task: p.TrainingTask, indices: Sequence[int], *, column_start: int = 0
) -> dict[str, Any]:
    from r0.modules.generation.lib.requested_inspection import validate_requested_replay

    if (
        not 1 <= len(indices) <= 16
        or any(type(i) is not int or not 0 <= i < len(task.inputs) for i in indices)
        or type(column_start) is not int
        or not 0 <= column_start <= 4095
    ):
        raise ValueError("quality inspection requires bounded original rows and column")
    record = json.loads(task.recipe_json)
    task_id = record.get("task_id")
    if type(task_id) is not int or not quality_record_matches(record, request, task_id):
        raise ValueError("quality inspection request or retained attempt binding differs")
    receipt = record["quality_retry"]
    attempts = receipt["attempts"]
    selected_index = len(attempts) - 1
    source_request, _ = effective_source(request, task_id, selected_index)
    selected = replay_quality_source(attempts[-1]["source"], source_request, task_id)
    expected = quality_output(selected, receipt)
    validate_requested_replay(task, expected, observed=False)
    first_request, _ = effective_source(request, task_id, 0)
    first = (
        selected
        if selected_index == 0
        else replay_quality_source(attempts[0]["source"], first_request, task_id)
    )
    if column_start >= first.inputs.shape[1] or column_start >= selected.inputs.shape[1]:
        raise ValueError("quality comparison column exceeds retained candidate width")
    columns = (
        attempts[-1]["columns"] if receipt["accepted"] else list(range(selected.inputs.shape[1]))
    )
    returned_column = columns.index(column_start) if column_start in columns else None
    context_only = receipt["policy"]["version"] == "source-quality-policy-context-v2"
    details: list[dict[str, Any]] = []
    for index, attempt in enumerate(attempts):
        statistics = None if attempt["filter"] is None else attempt["filter"]["statistics"]
        details.append(
            {
                "attempt": index,
                "reason": attempt["reason"],
                "accepted": attempt["reason"] == "accepted",
                "returned": index == selected_index,
                "retention_coin": attempt["coin"],
                "retained_columns": attempt["columns"],
                "source": {
                    "seed": attempt["source"]["seed"],
                    "task_id": attempt["source"]["task_id"],
                },
                "filter_statistics": None
                if statistics is None
                else {
                    **{
                        key: statistics[key]
                        for key in ("baseline_mse", "forest_mse", "pvalue", "filtered", "reason")
                    },
                    "valid_oob_rows": len(statistics["valid_rows"]),
                    "row_scope": "context positions" if context_only else "all candidate rows",
                },
            }
        )
    result = {
        "version": "request-quality-diagnostics-v1",
        "kind": "source-quality-retry",
        "episode_id": task.episode_id,
        "source_task_id": task.source_task_id,
        "rows": list(indices),
        "request_sha256": hashlib.sha256(canonical(asdict(request)).encode()).hexdigest(),
        "accepted": receipt["accepted"],
        "exhausted": receipt["exhausted"],
        "selected_attempt": selected_index,
        "policy": receipt["policy"],
        "attempts": details,
        "selection_scope": "context-only"
        if context_only
        else "legacy all-row/query-dependent selection",
        "selection_training_boundary": "context-only selection; acceptance is reported separately"
        if context_only
        else "not eligible for training acknowledgement",
        "comparison": {
            "meaning": (
                "First attempted candidate versus returned candidate, not row "
                "filtering. Candidate mechanisms/rows may differ."
            ),
            "original_column": column_start,
            "returned_column": returned_column,
            "first_attempt": context_distributions(first, column_start),
            "returned": context_distributions(task, returned_column),
            "returned_disposition": "accepted"
            if receipt["accepted"]
            else "exhausted final candidate; not accepted",
        },
        "qualification": (
            "Exact request, every retained attempt/filter and every returned task "
            "field validated; no filter refitting."
        ),
        "limitations": (
            "Charts replay the first retained candidate and returned task only. "
            "Other rejected arrays are not shown. Filter statistics are source "
            "diagnostics, not evidence of downstream usefulness."
        ),
    }
    if len(canonical(result).encode()) > min(1024**2, request.max_bytes):
        raise ValueError("quality diagnostic response exceeds byte bound")
    return result
