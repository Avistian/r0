"""Context-fitted typed packing; queries cannot change fitted state or fallbacks."""

import math
from collections import Counter
from dataclasses import dataclass, replace
from typing import cast

import torch

from r0.modules.episodes import CompactPredictorView, Feature, PredictorView, Row, Value
from r0.modules.model.lib.contracts import InputMask, LearnerConfig

KINDS = ("continuous", "count", "binary", "categorical", "ordinal", "timestamp")


@dataclass
class Packed:
    view: PredictorView | CompactPredictorView
    numeric: torch.Tensor
    category: torch.Tensor
    state: torch.Tensor
    kinds: torch.Tensor
    targets: torch.Tensor
    location: float
    scale: float
    record: dict[str, object]


def selected(mask: tuple[bool, ...] | None, size: int) -> list[int]:
    if mask is None:
        return list(range(size))
    if len(mask) != size or any(type(v) is not bool for v in mask):
        raise ValueError("mask must contain one bool per input slot")
    result = [i for i, keep in enumerate(mask) if keep]
    if not result:
        raise ValueError("mask must retain at least one entry on every axis")
    return result


def restrict(
    view: PredictorView | CompactPredictorView, mask: InputMask
) -> PredictorView | CompactPredictorView:
    if isinstance(view, CompactPredictorView):
        import numpy as np

        c = selected(mask.context, view.context_count)
        q = selected(mask.queries, view.row_count - view.context_count)
        f = selected(mask.features, len(view.features))
        rows = c + [view.context_count + i for i in q]
        return CompactPredictorView(
            task_type=view.task_type,
            features=tuple(view.features[i] for i in f),
            values=view.values[np.ix_(rows, f)],
            tags=view.tags[np.ix_(rows, f)],
            strings=view.strings,
            row_ids=tuple(view.row_ids[i] for i in rows),
            context_count=len(c),
            context_targets=tuple(view.context_targets[i] for i in c),
            classes=view.classes,
            class_provenance=view.class_provenance,
        )
    c = selected(mask.context, len(view.context))
    q = selected(mask.queries, len(view.queries))
    f = selected(mask.features, len(view.features))

    def row(value: Row) -> Row:
        return replace(value, values=tuple(value.values[i] for i in f))

    return replace(
        view,
        features=tuple(view.features[i] for i in f),
        context=tuple(row(view.context[i]) for i in c),
        context_targets=tuple(view.context_targets[i] for i in c),
        queries=tuple(row(view.queries[i]) for i in q),
    )


def fit_scale(values: list[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 1.0
    # Scale before summation/squaring so finite extreme context does not overflow.
    magnitude = max(abs(v) for v in values)
    if magnitude == 0:
        return 0.0, 1.0
    scaled = [v / magnitude for v in values]
    center = math.fsum(sorted(scaled)) / len(scaled)
    variance = math.fsum(sorted((v - center) ** 2 for v in scaled)) / len(scaled)
    location = center * magnitude
    scale = math.sqrt(variance) * magnitude
    return location, scale if scale > 0 else 1.0


def normalized(value: float, location: float, scale: float) -> float:
    # Divide before subtracting when the ordinary difference overflows.
    difference = value - location
    result = difference / scale if math.isfinite(difference) else value / scale - location / scale
    return result


def numeric_value(value: Value, feature: Feature, origin: int | float) -> float:
    if feature.kind == "ordinal":
        return float(feature.order.index(cast(str, value)))
    number = cast(int | float, value)
    # Subtract exact integers BEFORE float conversion (nanosecond timestamps).
    if feature.kind == "timestamp":
        number = number - origin
    try:
        result = float(number)
    except OverflowError as error:
        raise ValueError("numeric input exceeds float64 range") from error
    if not math.isfinite(result):
        raise ValueError("numeric input exceeds float64 range")
    return result


def pack(
    view: PredictorView | CompactPredictorView, config: LearnerConfig, device: torch.device
) -> Packed:
    if type(view) not in (PredictorView, CompactPredictorView):
        raise TypeError(
            "packing accepts only PredictorView or CompactPredictorView; "
            "episodes and query labels are forbidden"
        )
    if isinstance(view, CompactPredictorView):
        from r0.modules.model.lib.compact_packing import pack_compact

        return pack_compact(view, config, device)
    c, q, f = len(view.context), len(view.queries), len(view.features)
    if config.execution_profile == "a100-v1" and c + q > 60_000:
        raise ValueError("A100 candidate envelope exceeds 60000 total rows")
    if c > config.max_context or q > config.max_queries or f > config.max_features:
        raise ValueError("episode shape exceeds configured context/query/feature caps")
    if len(view.classes) > config.max_classes:
        raise ValueError("declared class count exceeds configured cap")
    rows = view.context + view.queries
    numbers = [[0.0] * f for _ in rows]
    categories = [[0] * f for _ in rows]
    states = [[0] * f for _ in rows]  # 0 observed, 1 missing, 2 all-missing context
    records: list[dict[str, object]] = []
    for j, feature in enumerate(view.features):
        observed = [row.values[j] for row in view.context if row.values[j] is not None]
        if feature.kind == "categorical":
            counts = Counter(cast(list[str], observed))
            vocabulary = sorted(counts, key=lambda x: (-counts[x], x))[: config.category_capacity]
            mapping = {value: i + 3 for i, value in enumerate(vocabulary)}
            for i, row in enumerate(rows):
                value = row.values[j]
                if value is None:
                    states[i][j] = 1
                else:
                    categories[i][j] = mapping.get(cast(str, value), 2 if value in counts else 1)
            records.append(
                dict(
                    name=feature.name,
                    kind=feature.kind,
                    vocabulary=vocabulary,
                    seen=sorted(counts),
                    codes="0 missing, 1 unknown, 2 rare, 3+ retained",
                )
            )
            continue
        origin: int | float = 0
        if feature.kind == "timestamp" and observed:
            origin = min(cast(list[int | float], observed))
        context_values = [numeric_value(value, feature, origin) for value in observed]
        location, scale = fit_scale(context_values)
        clipped: list[str] = []
        for i, row in enumerate(rows):
            value = row.values[j]
            if value is None:
                states[i][j] = 1
                continue
            if not observed:
                states[i][j] = 2
            x = normalized(numeric_value(value, feature, origin), location, scale)
            # Named, row-local saturation. Never refit or clip other queries on failure.
            if not math.isfinite(x) or abs(x) > 1e4:
                clipped.append(row.id)
                x = math.copysign(1e4, x)
            numbers[i][j] = x
        records.append(
            dict(
                name=feature.name,
                kind=feature.kind,
                origin=origin,
                location=location,
                scale=scale,
                all_missing=not observed,
                saturated_rows=clipped,
                saturation=1e4,
            )
        )
    location, scale = 0.0, 1.0
    if view.task_type == "regression":
        ys = [float(y) for y in view.context_targets]
        location, scale = fit_scale(ys)
        target_values = [normalized(y, location, scale) for y in ys]
        if any(not math.isfinite(y) or abs(y) > 1e4 for y in target_values):
            raise ValueError("context target normalization exceeds supported range")
        targets = torch.tensor(target_values, dtype=torch.float32, device=device).unsqueeze(-1)
    else:
        targets = torch.tensor(
            [view.classes.index(str(y)) for y in view.context_targets],
            dtype=torch.long,
            device=device,
        )
    return Packed(
        view,
        torch.tensor(numbers, dtype=torch.float32, device=device),
        torch.tensor(categories, dtype=torch.long, device=device),
        torch.tensor(states, dtype=torch.long, device=device),
        torch.tensor([KINDS.index(ft.kind) for ft in view.features], device=device),
        targets,
        location,
        scale,
        dict(features=records, target_location=location, target_scale=scale),
    )


PackedInput = Packed
pack_input = pack
