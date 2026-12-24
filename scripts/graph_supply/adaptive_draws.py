"""Limit priority search to a small, predetermined fraction of the existing slots."""

from dataclasses import dataclass

import numpy as np

from . import adaptive, campaign

MAX_REDRAWS = 2


def eligible(stage, rows, width):
    lo, hi = (160, 640) if stage == "A" else (400, 1024)
    return lo <= rows <= hi and 4 <= width <= 64


def slots(series):
    """Offer up to 15 positions per 200 to find about 10 qualifying tables.

    Select before seeing any generated data. Never move or resize a batch to
    reach the target. In long-context windows there may be fewer small slots.
    """
    result = []
    first = 0
    for case, end in zip(series.cases, series.ends, strict=True):
        role = case.role
        bank = [
            slot
            for g in series.groups[first:end]
            if eligible(case.stage, g.rows, g.width)
            for slot in g.slots
            if role(slot)[0] != "equal"
        ]
        rng = np.random.default_rng([45071, case.seed])
        size = min(len(bank), 15 * (case.count // 200))
        result.append(frozenset(map(int, rng.choice(bank, size=size, replace=False))))
        first = end
    return tuple(result)


@dataclass(frozen=True)
class Window:
    models: list
    targets: frozenset[int]
    directed: frozenset[int] | None = None

    def admit(self, example, row, redraws):
        if row["group"] == "equal" or row["status"] != "accepted" or row["oob"] != "accepted":
            raise ValueError("invalid curriculum candidate")
        vector = adaptive.describe(example, row)
        outcome = decide(self.models, vector, redraws)
        receipt = dict(outcome=outcome, vector=vector, redraws=redraws)
        if outcome == "redraw":
            return None, dict(row, focus=receipt, status="refused", reason="adaptive_redraw")
        return example, dict(row, focus=receipt)


def decide(models, vector, redraws):
    if type(redraws) is not int or not 0 <= redraws <= MAX_REDRAWS:
        raise ValueError("invalid curriculum refusal count")
    if adaptive.priority(models, vector):
        return "priority"
    return "redraw" if redraws < MAX_REDRAWS else "limit"


def attach(packet, series):
    if "adaptive" in packet:
        spec = packet["adaptive"]
        models = adaptive.require(packet, spec)
        if (
            series.total != packet["tables"]
            or series.cases[0].offset != campaign.start(packet["first"])
            or series.cases[0].stage != packet["stage"]
        ):
            raise ValueError("wrong curriculum segment")
        if "pressure" in spec:
            from .pressure import nominate

            first = 0
            windows = []
            for case, end in zip(series.cases, series.ends, strict=True):
                choices = nominate(case, series.groups[first:end], spec["pressure"])
                windows.append(Window(models, *choices))
                first = end
            series.focus = tuple(windows)
        else:
            series.focus = tuple(Window(models, chosen) for chosen in slots(series))
        series.focus_sha = spec["sha256"]
    return series
