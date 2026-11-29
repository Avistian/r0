"""Recognize the empty ZIP left by a completed all-rejected generation attempt."""

import json
import zipfile
from pathlib import Path
from typing import Any, cast


def completed_empty_failure(path: Path) -> bool:
    attempt = path.stem.removeprefix("data-")
    summary = path.parent / f"attempt-{attempt}.json"
    start = path.parent / f"start-{attempt}.json"
    if not summary.is_file() or not start.is_file() or path.stat().st_size != 22:
        return False
    try:
        with zipfile.ZipFile(path) as archive:
            if archive.namelist() or archive.comment:
                return False
        data: Any = json.loads(summary.read_text())
        admission: Any = json.loads(start.read_text())
        if type(data) is not dict or type(admission) is not dict:
            return False
        data = cast(dict[str, Any], data)
        admission = cast(dict[str, Any], admission)
        ids = admission.get("task_ids")
        errors = data.get("failed")
        if type(ids) is not list or type(errors) is not dict:
            return False
        ids = cast(list[Any], ids)
        errors = cast(dict[str, Any], errors)
        return (
            bool(ids)
            and all(type(i) is int and 0 <= i < 2**63 for i in ids)
            and len(ids) == len(set(ids))
            and set(errors) == {str(i) for i in ids}
            and all(type(v) is str and bool(v) for v in errors.values())
            and data.get("completed") == []
            and data.get("uncommitted") == []
            and data.get("status") in ("COMPLETE", "TIME_LIMIT")
        )
    except (ValueError, TypeError, zipfile.BadZipFile):
        return False
