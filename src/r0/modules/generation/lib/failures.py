"""Stage-bound failure provenance and conservative reason classification."""

from r0.modules.priors import (
    GenerationResourceError,
    MomentCertificationError,
    NumericalGenerationError,
)
from r0.modules.priors.lib.i2_exhaustion import I2ProposalExhaustedError


def mark_failure_stage(error: Exception, stage: str) -> None:
    # Retain the original exception class and traceback for public API callers.
    error.__dict__["_r0_generation_stage"] = stage


def failure_details(error: Exception, fallback_stage: str) -> dict[str, str]:
    recorded = error.__dict__.get("_r0_generation_stage")
    stage = (
        recorded
        if type(recorded) is str and recorded in ("source-generation", "observation")
        else fallback_stage
    )
    reason = (
        "proposal-exhausted"
        if isinstance(error, I2ProposalExhaustedError)
        else "resource-limit"
        if isinstance(error, (GenerationResourceError, MemoryError))
        else "uncertified-moments"
        if isinstance(error, MomentCertificationError)
        else "numerical-nonfinite"
        if isinstance(error, NumericalGenerationError)
        else "unclassified"
    )
    return {
        "failure_version": "generation-failure-v4"
        if reason == "proposal-exhausted"
        else "generation-failure-v3"
        if reason == "numerical-nonfinite"
        else "generation-failure-v2",
        "stage": stage,
        "reason": reason,
        "exception_type": type(error).__name__,
    }


def failure_bucket(record: dict[str, object]) -> str:
    fields = {"failure_version", "stage", "reason", "exception_type"}
    if not fields.intersection(record):
        return "unknown:unclassified"
    reasons = ("resource-limit", "uncertified-moments", "unclassified")
    if record.get("failure_version") == "generation-failure-v4":
        reasons = ("proposal-exhausted",)
    if record.get("failure_version") == "generation-failure-v3":
        reasons += ("numerical-nonfinite",)
    if (
        not fields <= record.keys()
        or record["failure_version"]
        not in ("generation-failure-v2", "generation-failure-v3", "generation-failure-v4")
        or record["stage"]
        not in ("source-generation", "observation", "producer", "producer-validation")
        or record["reason"] not in reasons
        or type(record["exception_type"]) is not str
    ):
        raise ValueError("invalid structured failure event")
    return f"{record['stage']}:{record['reason']}"
