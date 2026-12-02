"""Validate chosen learning-curve repeats and derive a fixed-budget relative skill."""

import math
from dataclasses import asdict
from typing import Any, cast

from r0.modules.generation.lib.solvability_records import (
    SolvabilityFold,
    SolvabilityProbe,
    SolvabilitySelectionPlan,
)


def _mapping(value: Any) -> dict[str, Any]:
    if type(value) is not dict:
        raise ValueError("invalid_report_mapping")
    return cast(dict[str, Any], value)


def _rows(value: Any, count: int) -> tuple[int, ...]:
    if (
        type(value) not in (list, tuple)
        or len(value) != count
        or any(type(v) is not int or v < 0 for v in value)
        or len(set(value)) != count
    ):
        raise ValueError("invalid_fold_row_identities")
    return tuple(value)


def _losses(value: Any, count: int) -> tuple[float, ...]:
    if (
        type(value) not in (list, tuple)
        or len(value) != count
        or any(
            type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 1 for v in value
        )
    ):
        raise ValueError("invalid_bounded_fold_losses")
    return tuple(map(float, value))


def read_probe(
    report: dict[str, Any], identity: str, plan: SolvabilitySelectionPlan
) -> SolvabilityProbe:
    status = report.get("status")
    reason = report.get("reason")
    source_status = status if status in ("available", "partial", "unavailable") else "invalid"
    source_reason = (
        reason
        if reason is None or type(reason) is str and len(reason) <= 256
        else "invalid_report_reason"
    )
    raw_definition = report.get("loss_definition")
    definition = (
        raw_definition
        if type(raw_definition) is str
        and raw_definition
        in (
            "classification error; balanced error averages only holdout-present classes",
            "squared_error / (holdout_variance_floor + squared_error)",
        )
        else None
    )
    folds: list[SolvabilityFold] = []
    try:
        protocol = _mapping(report.get("protocol"))
        expected = asdict(plan.protocol)
        if set(protocol) != set(expected):
            raise ValueError("learning_curve_protocol_mismatch")
        for key, wanted in expected.items():
            actual = protocol[key]
            if key == "train_sizes":
                if (
                    type(actual) not in (tuple, list)
                    or len(actual) != len(wanted)
                    or any(
                        type(a) is not int or a != b for a, b in zip(actual, wanted, strict=True)
                    )
                ):
                    raise ValueError("learning_curve_protocol_mismatch")
            elif type(actual) is not type(wanted) or actual != wanted:
                raise ValueError("learning_curve_protocol_mismatch")
        if status not in ("available", "partial"):
            raise ValueError("learning_curve_unavailable")
        if definition is None:
            raise ValueError("unsupported_learning_curve_loss_definition")
        raw_folds = report.get("folds")
        if type(raw_folds) is not list:
            raise ValueError("invalid_fold_count")
        fold_records = cast(list[Any], raw_folds)
        if len(fold_records) > len(plan.protocol.train_sizes) * plan.protocol.repeats:
            raise ValueError("invalid_fold_count")
        selected: list[dict[str, Any]] = []
        for entry in fold_records:
            raw = _mapping(entry)
            if type(raw.get("train_size")) is int and raw["train_size"] == plan.train_size:
                selected.append(raw)
        if len(selected) != plan.protocol.repeats:
            raise ValueError("incomplete_requested_repeats")
        repeats: list[int] = []
        for raw in selected:
            repeat = raw.get("repeat")
            if (
                type(repeat) is not int
                or not 0 <= repeat < plan.protocol.repeats
                or raw.get("status") != "available"
            ):
                raise ValueError("unavailable_or_invalid_repeat")
            repeats.append(repeat)
            fit = _rows(raw.get("fit_rows"), plan.train_size)
            hold = _rows(raw.get("holdout_rows"), plan.protocol.validation_rows)
            if set(fit) & set(hold):
                raise ValueError("overlapping_fit_holdout")
            losses = _mapping(raw.get("losses"))
            constant = _losses(losses.get("constant"), plan.protocol.validation_rows)
            model = _losses(losses.get(plan.model), plan.protocol.validation_rows)
            folds.append(SolvabilityFold(repeat, fit, hold, constant, model))
        if sorted(repeats) != list(range(plan.protocol.repeats)):
            raise ValueError("duplicate_or_missing_repeat")
        constant_loss = math.fsum(v for f in folds for v in f.constant_losses) / (
            plan.protocol.repeats * plan.protocol.validation_rows
        )
        model_loss = math.fsum(v for f in folds for v in f.model_losses) / (
            plan.protocol.repeats * plan.protocol.validation_rows
        )
        if constant_loss == 0:
            raise ValueError("zero_constant_loss_skill_undefined")
        skill = 1 - model_loss / constant_loss
        if not math.isfinite(skill):
            raise ValueError("nonfinite_relative_skill")
        category = (
            "low" if skill < plan.cutoffs[0] else "moderate" if skill < plan.cutoffs[1] else "high"
        )
        return SolvabilityProbe(
            identity,
            "available",
            None,
            source_status,
            source_reason,
            tuple(folds),
            skill,
            category,
            constant_loss,
            model_loss,
            definition,
        )
    except (ValueError, TypeError, OverflowError) as error:
        return SolvabilityProbe(
            identity,
            "unavailable",
            str(error),
            source_status,
            source_reason,
            tuple(folds),
            None,
            None,
            None,
            None,
            definition,
        )
