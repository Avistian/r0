"""Summarize every profile address, including refusals and failed comparisons."""

import math
import statistics
from collections import Counter, defaultdict

from graph_supply.worker import describe, matrix_cases


def _median(values):
    data = list(values)
    return statistics.median(data) if data else None


def _groups(rows, keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    for k in sorted(groups):
        yield dict(zip(keys, k, strict=True)), groups[k]


def _p95(values):
    seq = sorted(values)
    return seq[math.ceil(0.95 * len(seq)) - 1] if seq else None


def _times(rows):
    completed = [r for r in rows if r["status"] == "ok"]
    return dict(
        attempts=len(rows),
        refused=sum(r["status"] == "refused" for r in rows),
        incomplete=sum(r["status"] not in ("ok", "refused") for r in rows),
        median_wall_s=_median(r["wall"] for r in completed),
        p95_wall_s=_p95(r["wall"] for r in completed),
        total_wall_s=sum(r["wall"] for r in rows),
        peak_kib=max(r["peak_kib"] for r in rows),
    )


def matrix(rows):
    results = []
    for group, items in _groups(rows, ("kind", "mechanism", "rows", "width")):
        fits = [r["fit_rows"] for r in items if r["status"] == "ok"]
        if group["width"] != 512 or any(n > 4096 for n in fits):
            raise ValueError("unexpected kernel dimensions")
        results.append(
            dict(
                **group,
                **_times(items),
                fit_rows=max(fits, default=None),
                median_fit_s=_median(r["fit_s"] for r in items if "fit_s" in r),
                median_emit_s=_median(r["emit_s"] for r in items if "emit_s" in r),
            )
        )
    return results


def equal_weight(rows):
    results = []
    for group, items in _groups(rows, ("family", "classes", "rows", "width")):
        raw = [r for r in items if r["status"] == "ok"]
        passed = [r for r in raw if r["outcome"] == "accepted"]
        if (
            group["rows"] != 4096
            or group["width"] != 512
            or any(r["shape"] != [4096, 512] for r in raw)
            or any(r["packed"] != [4096, 512] for r in passed)
        ):
            raise ValueError("Equal-weight must emit full width 512")
        results.append(
            dict(
                **group,
                **_times(items),
                generated=len(raw),
                admitted=len(passed),
                median_raw_s=_median(r["raw_s"] for r in raw),
                admitted_s=_median(r["wall"] for r in passed),
                outcomes="|".join(sorted(r.get("outcome", r["status"]) for r in items)),
            )
        )
    return results


def _raw_route_valid(pair):
    """Only direct mechanisms and pre-observation refusals lack a raw comparison."""
    scheduled = (
        "slot" in pair or pair.get("kind") == "scheduled" or pair.get("section") == "scheduled"
    )
    compared = "columns" in pair or "fit_rows" in pair
    fields = ("raw_ks", "raw_class_gap", "route_ok", "raw_pass")
    if not (scheduled and compared) and not any(k in pair for k in fields):
        return True
    return (
        pair.get("raw_pass") is True
        and pair.get("route_ok") is True
        and 0 <= pair.get("raw_ks", math.inf) < 0.02
        and 0 <= pair.get("raw_class_gap", math.inf) <= 0.01
    )


def _valid(pair, *, variable_width):
    width = pair["width"] if variable_width else 512
    return (
        type(width) is int
        and 1 <= width <= 512
        and pair["columns"] == width
        and 0 < pair["fit_rows"] <= 4096
        and pair["original"] == pair["optimized"]
        and not pair["failed_columns"]
        and 0 <= pair["max_ks"] < 0.02
        and 0 <= pair["target_ks"] < 0.02
        and 0 <= pair["class_gap"] <= 0.01
        and _raw_route_valid(pair)
        and pair["passed"]
    )


def parity(rows, *, variable_width=False):
    pairs = []
    refused = failed = incomplete = 0
    for row in rows:
        if row["status"] != "ok" or row.get("filter_error"):
            incomplete += 1
        elif "columns" in row:
            pairs.append(row)
            failed += not _valid(row, variable_width=variable_width)
        else:
            before, after = row.get("before_refused"), row.get("after_refused")
            if (
                before
                and (
                    before == after
                    or (
                        before == "nonfinite graph"
                        and str(after).startswith("nonfinite graph rows ")
                    )
                )
                and _raw_route_valid(row)
            ):
                refused += 1
            else:
                failed += 1
    return dict(
        attempts=len(rows),
        comparable=len(pairs),
        both_refused=refused,
        incomplete=incomplete,
        failed=failed,
        identical=sum(r["identical"] for r in pairs),
        median_reference_s=_median(r["reference_s"] for r in pairs if "reference_s" in r),
        median_candidate_s=_median(r["optimized_s"] for r in pairs if "optimized_s" in r),
        max_ks=max((max(r["max_ks"], r.get("raw_ks", 0.0)) for r in pairs), default=None),
        max_target_ks=max((r["target_ks"] for r in pairs), default=None),
        max_class_gap=max(
            (max(r["class_gap"], r.get("raw_class_gap", 0.0)) for r in pairs), default=None
        ),
        baseline_pass=sum(r["original"] for r in pairs),
        candidate_pass=sum(r["optimized"] for r in pairs),
        flips=sum(r["original"] != r["optimized"] for r in pairs),
        max_p_diff=max((abs(r["pvalue"] - r["new_pvalue"]) for r in pairs), default=None),
    )


def comparisons(rows):
    cases = [
        dict(
            kind="scheduled" if "slot" in r else "mechanism",
            source=r.get("group", r.get("mechanism")),
            **r,
        )
        for r in rows
    ]
    return [
        dict(**key, **parity(items)) for key, items in _groups(cases, ("kind", "source", "rows"))
    ]


def verify_all(events):
    # Rebuild the input panel independent of completion order. Duplicates,
    # missing fields and unplanned replacements must be detectable.
    expected = defaultdict(Counter)
    keys = {}
    for case in matrix_cases():
        key = case[0]
        spec = describe(case)
        keys[key] = tuple(spec)
        expected[key][tuple(spec.values())] += 1
    seen = defaultdict(Counter)
    by = defaultdict(list)
    for r in events:
        k = r["section"]
        if k in ("host", "end"):
            continue
        if k not in keys or r.get("fit_rows", 0) > 4096 or r.get("routing_rows", 0) > 4096:
            raise ValueError("unexpected profile entry or oversized fit")
        if k in ("proposal", "replay") and r["status"] == "ok":
            p = r["proposal"]
            if (
                p.get("fit_rows", 0) > 4096
                or p.get("routing_rows", 0) > 4096
                or any(p[t] != r[t] for t in ("slot", "address", "group", "classes", "rows"))
            ):
                raise ValueError("invalid proposal")
        seen[k][tuple(r[t] for t in keys[k])] += 1
        by[k].append(r)
    if expected != seen:
        raise ValueError("incomplete or substituted profile cases")
    return by
