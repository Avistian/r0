"""Separate committed artifacts from recorded source acceptance decisions."""

from typing import Any

ACCEPTANCE_FIELDS: tuple[str, ...] = (
    "accepted_by_source",
    "exhausted_by_source",
    "source_acceptance_unassessed",
    "source_attempts",
    "source_rejected_attempts",
)


def bound_source_acceptance(record: dict[str, Any]) -> dict[str, int]:
    """Count an already request-bound record, without trusting its display card.

    Call only after record_matches validates the complete retained construction.
    Other recipes have no common acceptance contract and remain unassessed.
    Source acceptance is neither scientific usefulness nor downstream quality.
    """
    counts = dict.fromkeys(ACCEPTANCE_FIELDS, 0)
    if "quality_retry" in record:
        receipt = record["quality_retry"]
        accepted = receipt["accepted"]
        counts["accepted_by_source"] = int(accepted)
        counts["exhausted_by_source"] = int(not accepted)
        counts["source_attempts"] = len(receipt["attempts"])
        counts["source_rejected_attempts"] = len(receipt["attempts"]) - int(accepted)
        return counts
    recipe = record["recipe"]
    if recipe.get("version") != "tabicl-retried-source-r0-v1":
        counts["source_acceptance_unassessed"] = 1
        return counts
    attempts = recipe["attempts"]
    last = attempts[-1]
    filtered = last["filter_record"]
    statistics = None if filtered is None else filtered["statistics"]
    accepted = last["postprocess"]["valid"] and (statistics is None or not statistics["filtered"])
    counts["accepted_by_source"] = int(accepted)
    counts["exhausted_by_source"] = int(not accepted)
    counts["source_attempts"] = len(attempts)
    counts["source_rejected_attempts"] = len(attempts) - int(accepted)
    return counts


def acceptance_summary(counts: dict[str, int], requested: int) -> dict[str, Any]:
    return {
        **{field: counts.get(field, 0) for field in ACCEPTANCE_FIELDS},
        "accepted_target_remaining": requested - counts.get("accepted_by_source", 0),
        "source_acceptance_status": (
            "COMPLETE" if counts.get("accepted_by_source", 0) == requested else "UNPROVEN"
        ),
        "source_acceptance_basis": (
            "validated retained source decisions; other recipes unassessed; "
            "not scientific usefulness or downstream training acceptance"
        ),
    }


def selection_allows_training(record: dict[str, Any]) -> bool:
    """Identify context-isolated selection in a request-bound source record.

    Call only on a request-bound record. Legacy records remain replayable and
    skippable; source acceptance alone does not make their selection trainable.
    """
    recipe = record["recipe"]
    if (
        recipe.get("version") == "tabicl-retried-source-r0-v1"
        and recipe["request"]["version"] != "tabicl-retry-request-context-v2"
    ):
        return False
    return "quality_retry" not in record or record["quality_retry"]["policy"]["version"] == (
        "source-quality-policy-context-v2"
    )
