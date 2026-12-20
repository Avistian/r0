"""Memory-aware batching for a real table shape, with explicit calibration trials."""

import math
from dataclasses import dataclass, replace

from . import demand

LOW, HIGH, TARGET = 65.0, 72.0, 69.0


def resident_capacity(n, f):
    """Retained-activation cap with room for copies and allocator variability."""
    return max(1, int((70.0 - 0.38) / (resident_gib(n, f, 1) - 0.38)))


def resident_gib(n, f, b):
    # Conservative regression head. Fit to 130 resident cases on A100 with
    # pooled BF16 activations. Refit in docs/verification/graph-supply/resident_fit.py.
    return 0.38 + b * (0.00030592 * n + 0.0023992 * f + 0.000017364 * n * f)


def _long_gib(n, f, b, cols, row_tile):
    # Provisional upper envelopes for the peaks of different backward
    # phases, calibrated separately from the retained-activation model.
    grid = b * n * f / 1e6
    persistent = 0.8 + 0.51 * grid
    icl = 0.00032 * b * n
    col = 9.6 * b * n * cols / 1e6
    row = 9.0 * row_tile * (f + 4) / 1e6
    return persistent + max(icl, col, row)


@dataclass(frozen=True)
class Plan:
    rows: int
    width: int
    batch: int
    columns: int
    row_tile: int
    recompute: bool

    @property
    def peak_gib(self):
        if self.recompute:
            return _long_gib(self.rows, self.width, self.batch, self.columns, self.row_tile)
        return resident_gib(self.rows, self.width, self.batch)

    def balanced(self):
        """Keep the peak tile bound and split count without a tiny tail.

        Only the row-stage attention is independent over rows. The context
        key set, number of features and every example stay unchanged.
        """
        total = self.rows * self.batch
        parts = (total + self.row_tile - 1) // self.row_tile
        return replace(self, row_tile=(total + parts - 1) // parts)

    def options(self):
        from r0.modules.model import TableSchedule

        return dict(
            schedule=TableSchedule(
                columns=self.columns,
                rows=self.row_tile,
                recompute=self.recompute,
                pooled=True,
                packed=True,
                bf16_grid=True,
            )
        )

    def smaller(self):
        if not self.recompute:
            if self.batch > 1:
                b = max(1, int(0.9 * self.batch))
                return _resident(self.rows, self.width, b)
            return _checkpoint(self.rows, self.width, 1, limit=self.peak_gib * 0.7)
        if self.batch > 1:
            return replace(self, batch=self.batch - 1)
        if self.columns <= 1 and self.row_tile <= 1:
            raise ValueError("no smaller measured configuration available")
        return replace(
            self, columns=max(1, self.columns * 3 // 4), row_tile=max(1, self.row_tile * 3 // 4)
        )

    def adjust(self, measured):
        """Propose a new probe, never assume that an extrapolation passed."""
        if not math.isfinite(measured) or measured <= 0:
            raise ValueError("invalid measured peak")
        if measured > HIGH:
            return self.smaller()
        if measured >= LOW:
            return self
        growth = min(1.25, TARGET / measured)
        if self.recompute:
            return replace(
                self,
                columns=min(self.width, int(self.columns * growth)),
                row_tile=min(65535, self.batch * self.rows, int(self.row_tile * growth)),
            )
        b = int(self.batch * growth)
        return _resident(self.rows, self.width, b)


def _resident(n, f, b):
    return Plan(n, f, b, f, min(65535, b * n), False)


def _checkpoint(n, f, b, *, limit=TARGET):
    available = limit - 0.8 - 0.51 * b * n * f / 1e6
    cols = max(1, min(f, int(available * 1e6 / (9.6 * n * b))))
    row_tile = max(1, min(b * n, 65535, int(available * 1e6 / (9 * (f + 4)))))
    return Plan(n, f, b, cols, row_tile, True)


def select(n, f):
    """Choose cardinality without bucketing either data axis."""
    if type(n) is not int or type(f) is not int or not 64 <= n <= 60000 or not 1 <= f <= 512:
        raise ValueError("outside the three-stage training envelope")
    b = int((71.1 - 0.38) / (resident_gib(n, f, 1) - 0.38))
    if b and (n <= demand.STAGES[0] or n * f <= demand.STAGES[0] * 512):
        return _resident(n, f, b)
    plan = _checkpoint(n, f, 2)
    if plan.peak_gib > HIGH:
        plan = _checkpoint(n, f, 1)
    if plan.peak_gib > HIGH:
        raise ValueError("requires independent measurement at this size")
    return plan


# Frozen after the held-out interleaved comparison on the 80 GiB card.
# Both specialists were measured. Use the higher peak, rounded up.
_FIRST = {(4096, 256): (4, 68.74), (4096, 512): (2, 67.13)}


@dataclass(frozen=True)
class FirstBlock(Plan):
    """Checkpoint only the first induced column block at the two measured sizes."""

    checkpoint_first: bool = True

    def __post_init__(self):
        if (
            (self.rows, self.width) not in _FIRST
            or self.batch != _FIRST[self.rows, self.width][0]
            or (
                self.recompute
                or not self.checkpoint_first
                or self.columns != self.width
                or self.row_tile != self.batch * self.rows
            )
        ):
            raise ValueError("unmeasured partial checkpoint plan")

    @property
    def peak_gib(self):
        return _FIRST[self.rows, self.width][1]

    def options(self):
        schedule = super().options()["schedule"]
        return dict(schedule=replace(schedule, checkpoint_first=True))

    def smaller(self):
        return select(self.rows, self.width)


def first_block(n, f):
    """Return a partial checkpoint schedule only at the two calibrated sizes."""
    if (n, f) not in _FIRST:
        return None
    b, _ = _FIRST[n, f]
    return FirstBlock(n, f, b, f, n * b, False)


def measured(n, f):
    """Apply measured overrides only at known points. Keep true dimensions."""
    base = select(n, f)
    paired = first_block(n, f)
    if paired:
        return paired
    # Reserve additional margin for the co-resident sweep inputs.
    if (n, f) == (1024, 64):
        return _resident(n, f, 43)
    if (n, f) == (257, 19):
        return _resident(n, f, 333)
    return base
