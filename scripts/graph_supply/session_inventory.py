"""Bind a stage-local optimizer cursor to an ordered set of planned input windows.

The shape plan is distinct from a replay receipt. Actual draws, overflow
grants, arrival order and prepared bytes are still checked separately.
"""

import hashlib
import re
from dataclasses import replace

from . import campaign, curriculum, variable_pool


class Inventory:
    """Read the selected stage's records from the dry-run windows file."""

    def __init__(self, rows):
        entries = {}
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
                or window.end > campaign.TABLES
                or not isinstance(mark, str)
                or not re.fullmatch("[0-9a-f]{64}", mark)
            ):
                raise ValueError("invalid input inventory window")
            if previous is None:
                self.first = window
            elif (
                window.stage != previous.stage
                or window.first != previous.end
                or window.index != previous.index + 1
                or window.seed != previous.seed + 1
            ):
                raise ValueError("nonconsecutive input inventory")
            entries[window.first - self.first.first] = (window, mark)
            previous = window
            digest.update(mark.encode("ascii"))
        if previous is None:
            raise ValueError("empty input inventory")
        self.count = previous.end - self.first.first
        self._entries = entries
        self.sha256 = digest.hexdigest()

    def bind(self, plan):
        if (
            plan.get("stage") != self.first.stage
            or plan.get("offset") != campaign.start(self.first.first)
            or plan.get("seed") != self.first.seed
            or plan.get("inventory_sha256", self.sha256) != self.sha256
        ):
            raise ValueError("stage plan disagrees with input inventory")
        return dict(plan, inventory_sha256=self.sha256)

    def boundary(self, cursor):
        if type(cursor) is not int or cursor != self.count and cursor not in self._entries:
            raise ValueError("cursor outside input inventory")

    def verify(self, cursor, series):
        """Check the whole chain before the first copy or optimizer update."""
        self.boundary(cursor)
        begin = 0
        for case, end in zip(series.cases, series.ends, strict=True):
            variable_pool.check_resources(case)
            if cursor not in self._entries:
                raise ValueError("unexpected window after input inventory")
            w, mark = self._entries[cursor]
            options = dict(
                recipe=case.recipe if w.stage == "A" else "C128M6",
                measured=hasattr(case, "batch_version"),
                screened=isinstance(case, variable_pool.Screened),
                balanced=isinstance(case, variable_pool.BalancedTall),
            )
            expected = w.case(**options)
            if (
                case != replace(expected, workers=case.workers, pages=case.pages)
                or w.identity(series.groups[begin:end], **options) != mark
            ):
                raise ValueError("wrong window or policy for input inventory")
            begin = end
            cursor += case.count
        if begin != len(series.groups):
            raise ValueError("unaccounted groups in input inventory")
