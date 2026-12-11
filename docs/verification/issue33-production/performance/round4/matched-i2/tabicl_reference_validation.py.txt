"""Pure receipt checks for reference timing and schema-conditioned comparison."""

import hashlib
import json
from pathlib import Path


def class_coverage(y, context, query, expected_classes: int) -> dict:
    """Describe label availability only; this does not qualify learning quality."""
    context_classes = sorted(set(y[context].tolist()))
    query_classes = sorted(set(y[query].tolist()))
    expected = list(range(expected_classes))
    return {
        "expected_classes": expected,
        "context_classes": context_classes,
        "query_classes": query_classes,
        "complete": context_classes == expected and query_classes == expected,
        "meaning": "label availability only; learning quality NOT_MEASURED",
    }


def snapshot_harness(driver: Path, out: Path) -> dict[str, str]:
    hashes = {}
    for name in (driver.name, "r0_i2_comparison_request.py", "tabicl_reference_validation.py"):
        content = driver.with_name(name).read_bytes()
        (out / name).write_bytes(content)
        hashes[name] = hashlib.sha256(content).hexdigest()
    return hashes


def output_errors(row: dict, *, rows: int, features: int, official: bool) -> list[str]:
    errors = []
    if row.get("finite") is not True:
        errors.append("nonfinite or unverified arrays")
    if row.get("shape") != ([1, rows, features] if official else [rows, features]):
        errors.append("input shape mismatch")
    if row.get("target_shape") != ([1, rows] if official else [rows]):
        errors.append("target shape mismatch")
    active = row.get("active_features")
    if official:
        active = active[0] if isinstance(active, list) and len(active) == 1 else None
    if type(active) is not int or not 1 <= active <= features:
        errors.append("invalid active feature count")
    if row.get("lengths") != [rows]:
        errors.append("row length mismatch")
    train = row.get("train_sizes")
    if not (
        isinstance(train, list)
        and len(train) == 1
        and type(train[0]) is int
        and 0 < train[0] < rows
    ):
        errors.append("invalid context boundary")
    return errors


def schema_alignment(
    traced_path: Path,
    reference_path: Path,
    *,
    task: str,
    seeds: list[int],
    rows: int,
    features: int,
    pin: str,
) -> tuple[dict[int, list[int]], dict]:
    """Accept only independently traced, hash-identical official fixed draws."""
    traced_bytes, reference_bytes = traced_path.read_bytes(), reference_path.read_bytes()
    traced, reference = json.loads(traced_bytes), json.loads(reference_bytes)
    for report in (traced, reference):
        if (
            report.get("status") != "COMPLETED"
            or report.get("source_commit") != pin
            or report.get("source_head_after") != pin
            or report.get("source_dirty_after") != ""
            or report.get("protocol") != "fixed"
            or report.get("task") != task
            or report.get("profile_diagnostic_only") is not False
            or report.get("implementation", "official-tabicl") != "official-tabicl"
        ):
            raise ValueError("schema/reference report identity or completed protocol mismatch")
    if (
        traced.get("schema_diagnostic_only") is not True
        or reference.get("schema_diagnostic_only", False) is not False
    ):
        raise ValueError("requires separate traced and uninstrumented reports")
    if traced.get("schema_trace_target") != (
        "src/tabicl/prior/graph_lib/_properties.py:sample_categorical_sizes"
    ):
        raise ValueError("unexpected schema tracing function")
    mappings = []
    for report in (traced, reference):
        mapping = {row["seed"]: row for row in report["results"]}
        if len(mapping) != len(report["results"]) or not set(seeds) <= mapping.keys():
            raise ValueError("duplicate or missing schema/reference seeds")
        mappings.append(mapping)
    result = {}
    for seed in seeds:
        t, r = (mapping[seed] for mapping in mappings)
        for row in (t, r):
            if row.get("status") != "ACCEPTED" or row.get("exit_code") != 0:
                raise ValueError("schema/reference seed was not accepted successfully")
            if output_errors(row, rows=rows, features=features, official=True):
                raise ValueError("schema/reference output shape or finite check failed")
            settings = row.get("settings", {})
            if (
                settings.get("batch_size") != 1
                or settings.get("min_features") != features
                or settings.get("max_features") != features
                or settings.get("max_seq_len") != rows
            ):
                raise ValueError("schema/reference requested shape mismatch")
        if t["settings"] != r["settings"] or t["prior_config"] != r["prior_config"]:
            raise ValueError("schema/reference generation settings differ")
        if not t.get("arrays_sha256") or t["arrays_sha256"] != r.get("arrays_sha256"):
            raise ValueError("traced and uninstrumented output hashes differ")
        schemas = t.get("proposed_feature_cardinalities", [])
        final = t.get("accepted_feature_cardinalities")
        if (
            not schemas
            or final != schemas[-1]
            or not isinstance(final, list)
            or len(final) != features
            or any(type(n) is not int or n < 0 or n == 1 for n in final)
        ):
            raise ValueError("invalid accepted-proposal cardinalities")
        result[seed] = final
    return result, {
        "traced_report": str(traced_path.resolve()),
        "traced_report_sha256": hashlib.sha256(traced_bytes).hexdigest(),
        "untraced_report": str(reference_path.resolve()),
        "untraced_report_sha256": hashlib.sha256(reference_bytes).hexdigest(),
        "array_hashes_verified": {str(seed): mappings[1][seed]["arrays_sha256"] for seed in seeds},
        "meaning": "accepted proposal cardinalities, not emitted column order after transforms",
    }
