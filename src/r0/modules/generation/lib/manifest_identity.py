"""Canonical JSON identity without Python's boolean/integer equality aliases."""

import json
from typing import Any


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON manifest key")
        result[key] = value
    return result


def _canonical(document: str) -> str:
    return json.dumps(
        json.loads(document, object_pairs_hook=_unique),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def same_manifest_document(stored: str, expected: str) -> bool:
    """Ignore whitespace/key order, but retain JSON number and boolean types.

    Callers admit document byte sizes before reading files. Duplicate keys and
    nonfinite JSON constants are rejected rather than assigned ambiguous identity.
    """
    return _canonical(stored) == _canonical(expected)
