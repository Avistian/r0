"""An addressable inventory of training inputs. No cloud calls or optimizer steps."""

import hashlib
import json
from dataclasses import asdict, dataclass, replace
from itertools import batched, groupby
from operator import attrgetter

from . import (
    campaign,
    equal,
    forest,
    graph,
    input_replay,
    measured_batches,
    observation,
    reuse,
    routing,
    variable,
    variable_pool,
)

VERSION = "graph-supply-windows-v1"
# Longer refills join complete triples only in Stage A. A saved cursor
# still identifies a single original window, even midway through a refill.
LATER_WIDTHS = (1, 2, 3)
EARLY_WIDTHS = (*LATER_WIDTHS, 6, 12)
# Window lengths follow the measured cases. The last window in each
# stage ends on a 200-slot boundary. A non-final A window spans four
# complete cycles of the classifier, regression and source inventory.
_PHASE = {"A": "contextA", "B": "long25", "C": "long60"}


@dataclass(frozen=True)
class Window:
    index: int
    stage: str
    first: int
    count: int
    seed: int

    @property
    def end(self):
        return self.first + self.count

    def case(self, *, recipe="C1024", balanced=False, measured=False, screened=False):
        if type(screened) is not bool or screened and recipe != observation.RECIPE:
            raise ValueError("invalid support screen recipe")
        if type(measured) is not bool:
            raise ValueError("invalid measured batch policy")
        if type(balanced) is not bool:
            raise ValueError("invalid binary balance policy")
        if recipe not in ("C1024", "C128", observation.RECIPE):
            raise ValueError("unrecognized height recipe")
        base = variable_pool.configuration(_PHASE[self.stage])
        if self.stage == "A" and recipe in ("C128", observation.RECIPE):
            # Use the measured 53 producers, while retaining the 40k planning window.
            base = replace(variable_pool.cases("linked")[0], count=base.count, recipe=recipe)
        if balanced and self.stage != "A":
            base = variable_pool.BalancedTall(**asdict(base))
        if screened and self.stage == "A":
            base = variable_pool.Screened(**asdict(base))
        if measured:
            base = measured_batches.apply(base)
        offset = campaign.start(self.first)
        campaign.start(self.end)
        if (
            not 0 < self.count <= base.count
            or self.first % 200
            or self.count % 200
            or type(self.seed) is not int
            or self.seed < 0
        ):
            raise ValueError("invalid curriculum window")
        return replace(base, count=self.count, seed=self.seed, offset=offset)

    def identity(self, groups, *, recipe="C1024", balanced=False, measured=False, screened=False):
        """Hash the plan before generation. Actual input digests are separate."""
        case = self.case(recipe=recipe, balanced=balanced, measured=measured, screened=screened)
        if sorted(s for g in groups for s in g.slots) != list(range(self.count)):
            raise ValueError("incomplete or overlapping table slots")
        shape = hashlib.sha256(
            json.dumps(
                dict(
                    versions=(
                        VERSION,
                        variable.VERSION,
                        graph.VERSION,
                        equal.VERSION,
                        forest.VERSION,
                        reuse.VERSION,
                        routing.VERSION,
                        forest.SIGNAL_VERSION,
                        input_replay.VERSION,
                        *((case.batch_version,) if measured else ()),
                        *((observation.VERSION,) if case.recipe == observation.RECIPE else ()),
                    ),
                    window=asdict(self),
                    case=asdict(case),
                    groups=[(g.rows, g.width, g.slots) for g in groups],
                ),
                sort_keys=True,
                separators=(",", ":"),
            ).encode()
        ).hexdigest()
        if not isinstance(case, variable_pool.BalancedTall):
            return shape
        # The role assignment is additional to the historical shape commitment.
        role = case.role
        bound = dict(
            shape=shape, version=case.balance_version, roles=[role(i) for i in range(case.count)]
        )
        return hashlib.sha256(
            json.dumps(bound, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()


@dataclass(frozen=True)
class Layout:
    """The cursor is a count of whole accepted tables since Stage A."""

    counts: tuple[int, int, int]
    seed: int

    def __post_init__(self):
        if (
            not isinstance(self.counts, tuple)
            or len(self.counts) != 3
            or any(type(c) is not int or c <= 0 or c % 200 for c in self.counts)
            or sum(self.counts) != campaign.TABLES
            or type(self.seed) is not int
            or self.seed < 0
        ):
            raise ValueError("invalid allocation or shape seed")

    def windows(self):
        first = index = 0
        for stage, count in zip(_PHASE, self.counts, strict=True):
            step = variable_pool.configuration(_PHASE[stage]).count
            for consumed in range(0, count, step):
                window = Window(index, stage, first, min(count - consumed, step), self.seed + index)
                yield window
                first = window.end
                index += 1

    def chains(self, width, *, cursor=0, later_width=1):
        """Refill at fixed, stage-local boundaries, even after an interruption."""
        for n, supported in ((width, EARLY_WIDTHS), (later_width, LATER_WIDTHS)):
            if type(n) is not int or n not in supported:
                raise ValueError("invalid chain width")
        self.at(cursor)
        for stage, windows in groupby(self.windows(), key=attrgetter("stage")):
            for chain in batched(windows, width if stage == "A" else later_width):
                # Slice the first surviving chain only after fixing the refill
                # points. Resuming must never change a later boundary.
                if chain[-1].first >= cursor:
                    yield tuple(w for w in chain if w.first >= cursor)

    def at(self, cursor):
        """Resume only from a committed window boundary, without replaying earlier RNG."""
        if type(cursor) is int and 0 <= cursor < campaign.TABLES:
            base = index = 0
            for stage, count in zip(_PHASE, self.counts, strict=True):
                step = variable_pool.configuration(_PHASE[stage]).count
                if cursor < base + count:
                    offset, gap = divmod(cursor - base, step)
                    if gap:
                        break
                    index += offset
                    return Window(
                        index, stage, cursor, min(step, base + count - cursor), self.seed + index
                    )
                index += (count + step - 1) // step
                base += count
        raise ValueError("expected exact start of a window")
