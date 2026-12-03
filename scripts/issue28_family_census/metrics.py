"""Independent graph arithmetic and report-only inspection summaries."""

from collections import Counter
from typing import Any


def structure(parents: tuple[tuple[int, ...], ...]) -> dict[str, int]:
    depths: list[int] = []
    components = list(range(len(parents)))
    for child, incoming in enumerate(parents):
        if any(not 0 <= parent < child for parent in incoming):
            raise ValueError("census encountered non-forward graph")
        depths.append(1 + max((depths[parent] for parent in incoming), default=-1))
        for parent in incoming:
            old, new = components[child], components[parent]
            components = [new if value == old else value for value in components]
    return {
        "nodes": len(parents),
        "edges": sum(map(len, parents)),
        "depth": max(depths),
        "components": len(set(components)),
    }


def distribution(records: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "count": len(records),
        **{
            axis: dict(sorted(Counter(str(row[axis]) for row in records).items()))
            for axis in ("depth", "edges", "components", "task_type")
        },
        "score_std": [row["score_std"] for row in records],
        "distinct_mechanism_records": len({row["mechanism_sha256"] for row in records}),
        "distinct_structures": len({row["structure_sha256"] for row in records}),
    }


def summarize(records: list[dict[str, Any]], families: tuple[str, ...]) -> dict[str, Any]:
    summaries: dict[str, Any] = {}
    for family in families:
        rows = [r for r in records if r["family"] == family and r["kind"] == "sampled"]
        valid = [r for r in rows if r["status"] == "PASS"]
        included = [r for r in valid if r["inspection_included"]]
        summaries[family] = {
            "attempted": len(rows),
            "saved": len(valid),
            "failed": len(rows) - len(valid),
            "reasons": dict(Counter(r["reason"] for r in rows if r["status"] != "PASS")),
            "flags": dict(Counter(flag for r in valid for flag in r["flags"])),
            "before_inspection_view": distribution(valid),
            "after_inspection_view": distribution(included),
            "inspection_excluded": len(valid) - len(included),
        }
    return summaries
