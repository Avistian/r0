"""Malformed comparison receipts must not qualify schema-conditioned timings."""

import copy
import importlib.util
import json
from array import array
from pathlib import Path
from typing import Any

import pytest

_path = Path(__file__).parents[2] / "scripts/tabicl_reference_validation.py"
_spec = importlib.util.spec_from_file_location("tabicl_reference_validation", _path)
assert _spec is not None
assert _spec.loader is not None
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)


def receipts() -> tuple[dict[str, Any], dict[str, Any]]:
    row: dict[str, Any] = {
        "seed": 173,
        "status": "ACCEPTED",
        "exit_code": 0,
        "finite": True,
        "shape": [1, 16, 2],
        "target_shape": [1, 16],
        "active_features": [2],
        "lengths": [16],
        "train_sizes": [8],
        "arrays_sha256": "a" * 64,
        "settings": {"batch_size": 1, "min_features": 2, "max_features": 2, "max_seq_len": 16},
        "prior_config": {"filter_unpredictable_datasets": True},
    }
    reference: dict[str, Any] = {
        "status": "COMPLETED",
        "source_commit": "pinned",
        "source_head_after": "pinned",
        "source_dirty_after": "",
        "protocol": "fixed",
        "task": "regression",
        "profile_diagnostic_only": False,
        "results": [row],
    }
    traced = copy.deepcopy(reference)
    traced["schema_diagnostic_only"] = True
    traced["schema_trace_target"] = (
        "src/tabicl/prior/graph_lib/_properties.py:sample_categorical_sizes"
    )
    traced["results"][0].update(
        proposed_feature_cardinalities=[[0, 0], [3, 0]], accepted_feature_cardinalities=[3, 0]
    )
    return traced, reference


def align(
    tmp_path: Path, traced: dict[str, Any], reference: dict[str, Any]
) -> tuple[dict[int, list[int]], dict[str, Any]]:
    paths = [tmp_path / "traced.json", tmp_path / "reference.json"]
    for path, report in zip(paths, (traced, reference), strict=True):
        path.write_text(json.dumps(report))
    return _module.schema_alignment(
        *paths, task="regression", seeds=[173], rows=16, features=2, pin="pinned"
    )


def test_traced_schema_binds_to_exact_uninstrumented_draw(tmp_path: Path) -> None:
    aligned, provenance = align(tmp_path, *receipts())
    assert aligned == {173: [3, 0]}
    assert provenance["array_hashes_verified"] == {"173": "a" * 64}
    assert len(provenance["traced_report_sha256"]) == 64


def test_missing_query_class_is_descriptive_without_inventing_coverage() -> None:
    coverage = _module.class_coverage(array("q", [0, 1, 0, 0]), slice(0, 2), slice(2, 4), 2)
    assert coverage["complete"] is False
    assert coverage["context_classes"] == [0, 1]
    assert coverage["query_classes"] == [0]


@pytest.mark.parametrize(
    ("field", "bad"),
    [
        ("arrays_sha256", "b" * 64),
        ("finite", False),
        ("exit_code", 1),
        ("shape", [1, 32, 2]),
        ("target_shape", [1, 15]),
        ("active_features", [0]),
        ("train_sizes", [16]),
        ("lengths", [15]),
        ("status", "TIMEOUT"),
        ("accepted_feature_cardinalities", [0, 0]),
    ],
)
def test_bad_row_cannot_supply_a_comparison_schema(tmp_path: Path, field: str, bad: object) -> None:
    traced, reference = receipts()
    traced["results"][0][field] = bad
    with pytest.raises(ValueError, match="schema|reference|traced|cardinalities"):
        align(tmp_path, traced, reference)


@pytest.mark.parametrize(
    ("field", "bad"),
    [
        ("source_commit", "other"),
        ("source_head_after", "other"),
        ("source_dirty_after", " M source.py"),
        ("schema_diagnostic_only", False),
        ("schema_trace_target", "different_function"),
        ("profile_diagnostic_only", True),
        ("task", "classification"),
        ("protocol", "stage1"),
    ],
)
def test_incompatible_report_is_rejected(tmp_path: Path, field: str, bad: object) -> None:
    traced, reference = receipts()
    traced[field] = bad
    with pytest.raises(ValueError, match="schema|reference|traced|cardinalities"):
        align(tmp_path, traced, reference)
