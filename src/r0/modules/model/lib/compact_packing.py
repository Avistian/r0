"""Array packing with the scalar reference's context fitting and typed semantics."""

from typing import TYPE_CHECKING

import numpy as np
import torch
from numpy.typing import NDArray

from r0.modules.episodes import CompactPredictorView
from r0.modules.model.lib.compact_numeric import pack_column, timestamp_offset
from r0.modules.model.lib.contracts import LearnerConfig

if TYPE_CHECKING:
    from r0.modules.model.lib.preprocessing import Packed


def numeric_column(view: CompactPredictorView, j: int) -> tuple[NDArray[np.float32], int | float]:
    feature, c = view.features[j], view.context_count
    values, tags = view.values[:, j], view.tags[:, j]
    with np.errstate(over="ignore"):
        result = np.array(values, dtype=np.float32, copy=True)
    if feature.kind in ("continuous", "count", "binary") and (tags <= 1).all():
        return result, 0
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
        lookup = np.zeros(len(view.strings), dtype=np.float32)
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
            float_cells = tags == 1
            if float_cells.any():
                with np.errstate(over="ignore"):
                    result[float_cells] = np.fromiter(
                        (float(timestamp_offset(float(v), origin)) for v in values[float_cells]),
                        dtype=np.float32,
                    )
        if integer.any():
            lookup = np.zeros(len(view.strings), dtype=np.float32)
            try:
                with np.errstate(over="ignore"):
                    for k, number in integers.items():
                        lookup[k] = float(
                            timestamp_offset(number, origin)
                            if feature.kind == "timestamp"
                            else number
                        )
            except OverflowError as error:
                raise ValueError("numeric input exceeds float64 range") from error
            result[integer] = lookup[indices]
    result[tags == 0] = 0
    return result, origin


def pack_compact(
    view: CompactPredictorView,
    config: LearnerConfig,
    device: torch.device,
    *,
    all_categories: bool = False,
) -> "Packed":
    from r0.modules.model.lib.preprocessing import KINDS, Packed, pack_targets

    c, n, f = view.context_count, view.row_count, len(view.features)
    if config.scaled and n > 60_000:
        raise ValueError("A100 candidate envelope exceeds 60000 total rows")
    if c > config.max_context or n - c > config.max_queries or f > config.max_features:
        raise ValueError("episode shape exceeds configured context/query/feature caps")
    if len(view.classes) > config.max_classes:
        raise ValueError("declared class count exceeds configured cap")
    numbers = np.zeros((n, f), dtype=np.float32)
    categories = np.zeros((n, f), dtype=np.int64)
    states = np.asarray(view.tags == 0, dtype=np.int64)
    records: list[dict[str, object]] = []
    for j, feature in enumerate(view.features):
        observed = view.tags[:, j] != 0
        if feature.kind == "categorical":
            codes = view.values[observed, j].astype(np.intp)
            context_codes = view.values[:c, j][observed[:c]].astype(np.intp)
            keys, counts = np.unique(context_codes, return_counts=True)
            frequencies: dict[str, int] = {}
            for k, v in zip(keys, counts, strict=True):
                token = view.strings[int(k)]
                frequencies[token] = frequencies.get(token, 0) + int(v)
            limit = c if all_categories else config.category_capacity
            vocabulary = sorted(frequencies, key=lambda x: (-frequencies[x], x))[:limit]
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
        records.append(
            pack_column(
                values,
                observed,
                c,
                view.row_ids,
                feature.name,
                feature.kind,
                origin,
                numbers[:, j],
                states[:, j],
            )
        )
    tensor, location, scale = pack_targets(view, device)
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
