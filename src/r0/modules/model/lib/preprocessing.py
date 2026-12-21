"""Context-fitted typed packing; queries cannot change fitted state or fallbacks."""

import math
from collections import Counter
from dataclasses import dataclass, replace
from typing import cast

import numpy as np
import torch

from r0.modules.episodes import CompactPredictorView, Feature, PredictorView, Row, Value
from r0.modules.model.lib.compact_numeric import fit, normalize, pack_column, timestamp_offset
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


def pack_targets(
    view: PredictorView | CompactPredictorView, device: torch.device
) -> tuple[torch.Tensor, float, float]:
    if view.task_type != "regression":
        classes = torch.tensor(
            [view.classes.index(str(y)) for y in view.context_targets],
            dtype=torch.long,
            device=device,
        )
        return classes, 0.0, 1.0

    with np.errstate(over="ignore"):
        ys = np.asarray(view.context_targets, dtype=np.float32)
    if not np.isfinite(ys).all():
        raise ValueError("context target exceeds float32 range")
    center, scale = fit(ys)
    targets = normalize(ys, center, scale)
    if not np.isfinite(targets).all() or bool((np.abs(targets) > 1e4).any()):
        raise ValueError("context target normalization exceeds supported range")
    return torch.asarray(targets).unsqueeze(-1).to(device), float(center), float(scale)


def numeric_value(value: Value, feature: Feature, origin: int | float) -> float:
    if feature.kind == "ordinal":
        return float(feature.order.index(cast(str, value)))
    number = cast(int | float, value)
    try:
        result = float(timestamp_offset(number, origin) if feature.kind == "timestamp" else number)
    except OverflowError as error:
        raise ValueError("numeric input exceeds float64 range") from error
    if not math.isfinite(result):
        raise ValueError("numeric input exceeds float64 range")
    return result


def pack(
    view: PredictorView | CompactPredictorView,
    config: LearnerConfig,
    device: torch.device,
    *,
    all_categories: bool = False,
) -> Packed:
    if type(view) not in (PredictorView, CompactPredictorView):
        raise TypeError(
            "packing accepts only PredictorView or CompactPredictorView; "
            "episodes and query labels are forbidden"
        )
    if isinstance(view, CompactPredictorView):
        from r0.modules.model.lib.compact_packing import pack_compact

        return pack_compact(view, config, device, all_categories=all_categories)
    c, q, f = len(view.context), len(view.queries), len(view.features)
    if config.scaled and c + q > 60_000:
        raise ValueError("A100 candidate envelope exceeds 60000 total rows")
    if c > config.max_context or q > config.max_queries or f > config.max_features:
        raise ValueError("episode shape exceeds configured context/query/feature caps")
    if len(view.classes) > config.max_classes:
        raise ValueError("declared class count exceeds configured cap")
    return _pack_rows(view, device, c if all_categories else config.category_capacity)


def pack_monitor(view: PredictorView) -> Packed:
    """Prepare a bounded offline inference view, with queries outside the support budget.

    The training packers retain the 60,000 total row limit. The local validation
    reader may score up to 128 additional queries against 60,000 context rows.
    """
    if type(view) is not PredictorView:
        raise TypeError("validation requires a predictor view without query targets")
    if not (
        0 < view.context_count <= 60000
        and 0 < len(view.queries) <= 128
        and 0 < len(view.features) <= 256
        and len(view.classes) <= 10
    ):
        raise ValueError("outside the local monitoring envelope")
    return _pack_rows(view, torch.device("cpu"), LearnerConfig().category_capacity)


def _pack_rows(view: PredictorView, device: torch.device, category_limit: int) -> Packed:
    c, f = len(view.context), len(view.features)
    rows = view.context + view.queries
    numbers = np.zeros((len(rows), f), dtype=np.float32)
    row_ids = tuple(row.id for row in rows)
    categories = [[0] * f for _ in rows]
    # 0 observed, 1 missing, 2 all-missing context
    states = np.zeros((len(rows), f), dtype=np.int64)
    records: list[dict[str, object]] = []
    for j, feature in enumerate(view.features):
        observed = [row.values[j] for row in view.context if row.values[j] is not None]
        if feature.kind == "categorical":
            counts = Counter(cast(list[str], observed))
            vocabulary = sorted(counts, key=lambda x: (-counts[x], x))[:category_limit]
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
        with np.errstate(over="ignore"):
            values = np.fromiter(
                (
                    numeric_value(row.values[j], feature, origin)
                    if row.values[j] is not None
                    else 0
                    for row in rows
                ),
                dtype=np.float32,
            )
        present = np.fromiter((row.values[j] is not None for row in rows), dtype=np.bool_)
        records.append(
            pack_column(
                values,
                present,
                c,
                row_ids,
                feature.name,
                feature.kind,
                origin,
                numbers[:, j],
                states[:, j],
            )
        )
    targets, location, scale = pack_targets(view, device)
    return Packed(
        view,
        torch.asarray(numbers).to(device),
        torch.tensor(categories, dtype=torch.long, device=device),
        torch.asarray(states).to(device),
        torch.tensor([KINDS.index(ft.kind) for ft in view.features], device=device),
        targets,
        location,
        scale,
        dict(features=records, target_location=location, target_scale=scale),
    )


PackedInput = Packed
pack_input = pack
