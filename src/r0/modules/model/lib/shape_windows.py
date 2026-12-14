"""Plan compatible forward passes without crossing a caller's update boundary."""

from collections.abc import Sequence

from r0.modules.episodes import CompactPredictorView, PredictorView


def shape_microbatches(
    views: Sequence[PredictorView | CompactPredictorView], *, window: int = 32, microbatch: int = 32
) -> tuple[tuple[int, ...], ...]:
    """Preserve first-seen shape order and all tails, including a partial final window."""
    if type(window) is not int or not 32 <= window <= 64:
        raise ValueError("window must contain 32 to 64 tasks")
    if type(microbatch) is not int or not 8 <= microbatch <= 32:
        raise ValueError("microbatch must contain 8 to 32 tasks")
    result: list[tuple[int, ...]] = []
    for start in range(0, len(views), window):
        groups: dict[tuple[int, int, int, str], list[int]] = {}
        for i in range(start, min(start + window, len(views))):
            view = views[i]
            c = view.context_count
            # Context length and head must also match for unmasked, query-safe attention.
            key = (c + len(view.query_ids), len(view.features), c, view.task_type)
            groups.setdefault(key, []).append(i)
        for group in groups.values():
            for offset in range(0, len(group), microbatch):
                result.append(tuple(group[offset : offset + microbatch]))
    return tuple(result)
