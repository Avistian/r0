"""Retain the current producer session without comparing clocks across machines."""

import json
import os
from pathlib import Path
from typing import Any


def rolling_generation_segment(journal: Path, *, relative_to: Path) -> dict[str, Any]:
    events = [json.loads(line) for line in journal.read_text().splitlines()]
    opened = max(i for i, event in enumerate(events) if event["event"] == "opened")
    fields = (
        "event",
        "index",
        "pid",
        "execution_pid",
        "worker_started",
        "worker_finished",
        "monotonic",
        "time_ns",
    )
    return {
        "rolling_events": os.path.relpath(journal, relative_to),
        "rolling_current_open_event_index": opened,
        "rolling_opened_time_ns": events[opened]["time_ns"],
        "rolling_generation_events": [
            {key: event[key] for key in fields if key in event}
            for event in events[opened:]
            if event["event"] == "produced"
        ],
        "rolling_timing_scope": (
            "Only events after this GPU-process open are included; CPU preparation clocks "
            "are excluded. production_seconds sums worker spans, not wall throughput. "
            "Use update_spans to analyze concurrent production and finite backlog drain."
        ),
    }
