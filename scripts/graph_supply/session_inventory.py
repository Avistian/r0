"""Bind a stage-local optimizer cursor to an ordered set of planned input windows.

The shape plan is distinct from a replay receipt. Actual draws, overflow
grants, arrival order and prepared bytes are still checked separately.
"""

import hashlib
import re
from dataclasses import replace
from functools import lru_cache

from . import campaign, curriculum, variable_pool


@lru_cache(maxsize=32)
def _counts(stage, size):
    """Balance tags change with the offset. Specialist membership does not."""
    role = curriculum.Window(0, stage, 0, size, 1).case().role
    classes = sum(bool(role(i)[1]) for i in range(size))
    return classes, size - classes


class Inventory:
    """Read the selected stage's records from the dry-run windows file."""

    def __init__(self, rows):
        self.layout = None
        entries = {}
        self._counts = {}
        self._prefix = {0: (0, 0)}
        digest = hashlib.sha256()
        previous = None
        for row in rows:
            try:
                window = curriculum.Window(
                    row["index"], row["stage"], row["first"], row["tables"], row["seed"]
                )
                mark = row["shape_sha256"]
            except (TypeError, KeyError) as exc:
                raise ValueError("invalid input inventory") from exc
            if (
                window.stage not in ("A", "B", "C")
                or any(
                    type(n) is not int or n < 0
                    for n in (window.index, window.first, window.count, window.seed)
                )
                or window.first % 200
                or not window.count
                or window.count % 200
                or not isinstance(mark, str)
                or not re.fullmatch("[0-9a-f]{64}", mark)
            ):
                raise ValueError("invalid input inventory window")
            campaign.window_start(window.first, window.count)
            if previous is None:
                self.first = window
            elif (
                window.stage != previous.stage
                or window.first != previous.end
                or window.index != previous.index + 1
                or window.seed != previous.seed + 1
            ):
                raise ValueError("nonconsecutive input inventory")
            cursor = window.first - self.first.first
            counts = _counts(window.stage, window.count)
            if any(
                row.get(k, n) != n
                for k, n in zip(("classification", "regression"), counts, strict=True)
            ):
                raise ValueError("specialist counts disagree with input inventory")
            self._counts[cursor] = counts
            self._prefix[cursor + window.count] = tuple(
                a + b for a, b in zip(self._prefix[cursor], counts, strict=True)
            )
            entries[cursor] = (window, mark)
            previous = window
            digest.update(mark.encode("ascii"))
        if previous is None:
            raise ValueError("empty input inventory")
        self.count = previous.end - self.first.first
        self._entries = entries
        self.sha256 = digest.hexdigest()

    def require_stage(self, layout):
        """A diagnostic subset may be trained but cannot justify a stage transition."""
        if not isinstance(layout, curriculum.Layout):
            raise ValueError("missing complete campaign allocation")
        stage = self.first.stage
        index = "ABC".index(stage)
        if (
            self.first.first != next(layout.windows()).first + sum(layout.counts[:index])
            or self.count != layout.counts[index]
            or any(w != layout.at(w.first) for w, _ in self._entries.values())
        ):
            raise ValueError("input inventory differs from campaign allocation")
        self.layout = layout

    def bind(self, plan):
        if (
            plan.get("stage") != self.first.stage
            or plan.get("offset") != campaign.window_start(self.first.first, self.count)
            or plan.get("seed") != self.first.seed
            or plan.get("inventory_sha256", self.sha256) != self.sha256
        ):
            raise ValueError("stage plan disagrees with input inventory")
        heads = self._prefix[self.count]
        if plan.get("inventory_heads", list(heads)) != list(heads):
            raise ValueError("changed specialist input inventory")
        return dict(plan, inventory_sha256=self.sha256, inventory_heads=list(heads))

    def max_steps(self, head, target):
        """A last short accumulation is flushed once per head per window."""
        if type(target) is not int or target < 1:
            raise ValueError("invalid accumulation target")
        return sum((n[0 if head else 1] + target - 1) // target for n in self._counts.values())

    def endpoints(self, head):
        """Applied-table count due at each checkpoint for one specialist."""
        return tuple(pair[0 if head else 1] for cursor, pair in self._prefix.items() if cursor)

    def goal(self, head):
        return self._prefix[self.count][0 if head else 1]

    def check_progress(self, cursor, windows):
        self.check_counts(cursor, tuple(windows[k].tables for k in (True, False)))

    def check_counts(self, cursor, counts):
        self.boundary(cursor)
        if counts != self._prefix[cursor]:
            raise ValueError("specialist progress differs from the input inventory")

    def boundary(self, cursor):
        if type(cursor) is not int or cursor != self.count and cursor not in self._entries:
            raise ValueError("cursor outside input inventory")

    def verify(self, cursor, series):
        """Check the whole chain before the first copy or optimizer update."""
        self.boundary(cursor)
        begin = 0
        for case, end in zip(series.cases, series.ends, strict=True):
            variable_pool.check_resources(case, series=series)
            if cursor not in self._entries:
                raise ValueError("unexpected window after input inventory")
            w, mark = self._entries[cursor]
            options = dict(
                recipe=case.recipe if w.stage == "A" else "C128M6",
                measured=hasattr(case, "batch_version"),
                screened=isinstance(case, variable_pool.Screened),
                balanced=isinstance(case, variable_pool.BalancedTall),
            )
            method = getattr(self.layout, "expected_case", None)
            expected = method(w, options) if method else w.case(**options)
            if (
                case != replace(expected, workers=case.workers, pages=case.pages)
                or w.identity(series.groups[begin:end], **options) != mark
            ):
                raise ValueError("wrong window or policy for input inventory")
            begin = end
            cursor += case.count
        if begin != len(series.groups):
            raise ValueError("unaccounted groups in input inventory")


def allocation_key(layout):
    return [layout.seed, *layout.counts]


def check_completion(state, layout, inventory):
    """Rebind both plans and the verified input count to the operator's full allocation."""
    if inventory is None:
        raise ValueError("missing campaign inventory")
    planned = Inventory(inventory)
    planned.require_stage(layout)
    for who in state["identity"].values():
        plan = who["plan"]
        if plan.get("allocation") != allocation_key(layout):
            raise ValueError("missing or changed campaign allocation")
        if (
            planned.bind(plan) != plan
            or plan.get("diagnostic")
            or state["journal"].get("prepared_tables") != planned.count
            or state["cursor"] != planned.count
        ):
            raise ValueError("missing full online campaign inventory receipts")
