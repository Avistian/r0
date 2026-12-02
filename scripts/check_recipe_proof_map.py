"""Check complete public-type accounting, not the truth of scientific claims."""

import json
from pathlib import Path
from typing import Any, get_args

from r0.modules import priors as p

ROOT = Path(__file__).resolve().parents[1]


def recipe_types(value: Any = p.Recipe) -> set[str]:
    value = getattr(value, "__value__", value)
    members = get_args(value)
    if members:
        return set().union(*(recipe_types(member) for member in members))
    if isinstance(value, type):
        return {value.__name__}
    raise ValueError(f"unsupported recipe member: {value!r}")


def check() -> None:
    rows = [
        row
        for path in sorted((ROOT / "docs/research/recipe-proof-map").glob("records-*.json"))
        for row in json.loads(path.read_text())
    ]
    names = [row["recipe_type"] for row in rows]
    if len(set(names)) != len(names) or set(names) != recipe_types():
        raise ValueError("proof map must account for each current public Recipe type exactly once")
    required = {
        "direct_request",
        "nested_realization",
        "conditional_numeric",
        "source_law",
        "difficulty",
        "remaining",
        "evidence",
    }
    for row in rows:
        if not required <= row.keys() or not row["remaining"]:
            raise ValueError("each type needs separate proof dimensions and remaining requirements")
        if row["direct_request"] == "PASS_WITHIN_PACKET" and not row["evidence"]:
            raise ValueError("direct witness requires an evidence packet")
        if row["conditional_numeric"] == "PASS_WITHIN_PACKET" and not row.get("numeric_scope"):
            raise ValueError("numerical proof requires an explicit conditional scope")
    print(f"{len(rows)} public recipe types accounted for; semantic acceptance not evaluated")


if __name__ == "__main__":
    check()
