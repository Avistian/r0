"""Array packing with the scalar reference's context fitting and typed semantics."""

import math
from typing import TYPE_CHECKING

import numpy as np
import torch
from numpy.typing import NDArray

from r0.modules.episodes import CompactPredictorView
from r0.modules.model.lib.compact_numeric import pack_float_columns
from r0.modules.model.lib.contracts import LearnerConfig

if TYPE_CHECKING:
    from r0.modules.model.lib.preprocessing import Packed


def fit(values: NDArray[np.float64]) -> tuple[float, float]:
    if not values.size:
        return 0.0, 1.0
    magnitude = float(np.max(np.abs(values)))
    if magnitude == 0:
        return 0.0, 1.0
    scaled = values / magnitude
    # Keep correctly rounded, sorted summation rather than substituting mean/std.
    center = math.fsum(np.sort(scaled).tolist()) / len(scaled)
    variance = math.fsum(np.sort(np.float_power(scaled - center, 2)).tolist()) / len(scaled)
    location, scale = center * magnitude, math.sqrt(variance) * magnitude
    return location, scale if scale > 0 else 1.0


def normalize(values: NDArray[np.float64], location: float, scale: float) -> NDArray[np.float64]:
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        difference = values - location
        result = difference / scale
        overflow = ~np.isfinite(difference)
        result[overflow] = values[overflow] / scale - location / scale
    return result


def numeric_column(view: CompactPredictorView, j: int) -> tuple[NDArray[np.float64], int | float]:
    feature, c = view.features[j], view.context_count
    values, tags = view.values[:, j], view.tags[:, j]
    result = np.array(values, copy=True)
    integer = tags == 2
    indices = values[integer].astype(np.intp)
    used = np.unique(indices)
    integers: dict[int, int] = {}
    for k in used:
        value = view.integer_values[int(k)]
        assert value is not None
        integers[int(k)] = value
    origin: int | float = 0
    if feature.kind == "ordinal":
        mapping = {value: i for i, value in enumerate(feature.order)}
        observed = tags != 0
        codes = values[observed].astype(np.intp)
        lookup = np.zeros(len(view.strings), dtype=np.float64)
        for k in np.unique(codes):
            lookup[k] = mapping[view.strings[int(k)]]
        result[observed] = lookup[codes]
    else:
        if feature.kind == "timestamp":
            candidates: list[tuple[int | float, int]] = []
            float_rows = np.flatnonzero(tags[:c] == 1)
            if float_rows.size:
                first = int(float_rows[np.argmin(values[float_rows])])
                candidates.append((float(values[first]), first))
            integer_rows = np.flatnonzero(tags[:c] == 2)
            context_indices = values[integer_rows].astype(np.intp)
            keys, firsts = np.unique(context_indices, return_index=True)
            candidates.extend(
                (integers[int(k)], int(integer_rows[first]))
                for k, first in zip(keys, firsts, strict=True)
            )
            origin = min(candidates, key=lambda pair: (pair[0], pair[1]))[0] if candidates else 0
            # Float cells obey Python's float/int mixed subtraction. Integer
            # dictionary entries subtract exact integers before conversion.
            if np.any(tags == 1):
                result[tags == 1] = values[tags == 1] - float(origin)
        if integer.any():
            lookup = np.zeros(len(view.strings), dtype=np.float64)
            try:
                for k, number in integers.items():
                    lookup[k] = float(number - origin if feature.kind == "timestamp" else number)
            except OverflowError as error:
                raise ValueError("numeric input exceeds float64 range") from error
            result[integer] = lookup[indices]
    if not np.isfinite(result[tags != 0]).all():
        raise ValueError("numeric input exceeds float64 range")
    result[tags == 0] = 0
    return result, origin


def pack_compact(
    view: CompactPredictorView, config: LearnerConfig, device: torch.device
) -> "Packed":
    from r0.modules.model.lib.preprocessing import KINDS, Packed

    c, n, f = view.context_count, view.row_count, len(view.features)
    if config.execution_profile == "a100-v1" and n > 60_000:
        raise ValueError("A100 candidate envelope exceeds 60000 total rows")
    if c > config.max_context or n - c > config.max_queries or f > config.max_features:
        raise ValueError("episode shape exceeds configured context/query/feature caps")
    if len(view.classes) > config.max_classes:
        raise ValueError("declared class count exceeds configured cap")
    numbers = np.zeros((n, f), dtype=np.float32)
    categories = np.zeros((n, f), dtype=np.int64)
    states = np.asarray(view.tags == 0, dtype=np.int64)
    records: list[dict[str, object]] = []
    dense = pack_float_columns(view, numbers, states)
    for j, feature in enumerate(view.features):
        if j in dense:
            records.append(dense[j])
            continue
        observed = view.tags[:, j] != 0
        if feature.kind == "categorical":
            codes = view.values[observed, j].astype(np.intp)
            context_codes = view.values[:c, j][observed[:c]].astype(np.intp)
            keys, counts = np.unique(context_codes, return_counts=True)
            frequencies: dict[str, int] = {}
            for k, v in zip(keys, counts, strict=True):
                token = view.strings[int(k)]
                frequencies[token] = frequencies.get(token, 0) + int(v)
            vocabulary = sorted(frequencies, key=lambda x: (-frequencies[x], x))[
                : config.category_capacity
            ]
            mapping = {value: i + 3 for i, value in enumerate(vocabulary)}
            lookup = np.ones(len(view.strings), dtype=np.int64)
            for k in np.unique(codes):
                value = view.strings[int(k)]
                lookup[k] = mapping.get(value, 2 if value in frequencies else 1)
            categories[observed, j] = lookup[codes]
            records.append(
                dict(
                    name=feature.name,
                    kind=feature.kind,
                    vocabulary=vocabulary,
                    seen=sorted(frequencies),
                    codes="0 missing, 1 unknown, 2 rare, 3+ retained",
                )
            )
            continue
        values, origin = numeric_column(view, j)
        location, scale = fit(values[:c][observed[:c]])
        x = normalize(values[observed], location, scale)
        clipped = ~np.isfinite(x) | (np.abs(x) > 1e4)
        saturated = np.flatnonzero(observed)[clipped]
        x[clipped] = np.copysign(1e4, x[clipped])
        numbers[observed, j] = x
        all_missing = not bool(observed[:c].any())
        if all_missing:
            states[observed, j] = 2
        records.append(
            dict(
                name=feature.name,
                kind=feature.kind,
                origin=origin,
                location=location,
                scale=scale,
                all_missing=all_missing,
                saturated_rows=[view.row_ids[int(k)] for k in saturated],
                saturation=1e4,
            )
        )
    location, scale = 0.0, 1.0
    if view.task_type == "regression":
        ys = np.asarray(view.context_targets, dtype=np.float64)
        location, scale = fit(ys)
        targets = normalize(ys, location, scale)
        if not np.isfinite(targets).all() or bool((np.abs(targets) > 1e4).any()):
            raise ValueError("context target normalization exceeds supported range")
        tensor = torch.asarray(targets.astype(np.float32)).unsqueeze(-1).to(device)
    else:
        tensor = torch.tensor(
            [view.classes.index(str(y)) for y in view.context_targets],
            dtype=torch.long,
            device=device,
        )
    return Packed(
        view,
        torch.asarray(numbers).to(device),
        torch.asarray(categories).to(device),
        torch.asarray(states).to(device),
        torch.tensor([KINDS.index(ft.kind) for ft in view.features], device=device),
        tensor,
        location,
        scale,
        dict(features=records, target_location=location, target_scale=scale),
    )
