"""Candidate medium-model activation sizing. Only an A100 measurement can qualify it."""

from dataclasses import dataclass

from graph_supply import step_schedule

VERSION = "medium-bf16-v2.1"
TARGET = 68.0
TILE = 65535


def page(n):
    return (36 if n <= 4096 else 104 if n <= 25000 else 240) << 20


def _unit(n, f):
    # Three independent retained activation axes. The allowance varies with
    # attention width because padding and the tiled kernels change at 128/256.
    coefficient = 0.00016747 * n + 0.00098655 * f + 0.00000795929 * n * f
    allowance = (
        1.03 if f <= 8 else 1.01 if f <= 24 else 0.99 if f <= 96 else 1.03 if f <= 256 else 1.05
    )
    return coefficient * allowance


def resident(n, f, b):
    return 0.964 + b * _unit(n, f)


def _long(n, f, b, columns, tile):
    grid = n * b * f / 1e6
    persistent = 1.0 + 0.30 * grid
    temporary = max(0.00018 * n * b, 5.5e-6 * max(n * b * columns, tile * (f + 4)))
    return persistent + temporary


@dataclass(frozen=True)
class Plan(step_schedule.Plan):
    @property
    def peak_gib(self):
        if self.recompute:
            return _long(self.rows, self.width, self.batch, self.columns, self.row_tile)
        return resident(self.rows, self.width, self.batch)

    def smaller(self):
        raise ValueError("use the medium profile to choose a new trial")

    def adjust(self, measured):
        raise ValueError("use the medium profile to choose a new trial")


def capacity(n, f):
    """The proposal law needs this cheap operation once per attempted shape."""
    available = int((TARGET - 0.964) / _unit(n, f))
    recompute = available < 2 and n > 4096
    cap = min(2 if recompute else available, page(n) // (n * (4 * f + 8)))
    return cap, recompute


def select(n, f, *, batch=None, profile="medium"):
    """Keep N and F exact. Tile the row and column encoders for large tables."""
    if profile != "medium":
        raise ValueError("unmeasured model profile")
    if type(n) is not int or type(f) is not int or not 128 <= n <= 60000 or not 1 <= f <= 512:
        raise ValueError("shape outside training envelope")
    cap, recompute = capacity(n, f)
    b = cap if batch is None else batch
    if type(b) is not int or not 1 <= b <= cap:
        raise ValueError("exceeds training capacity")
    columns = f
    tile = min(n * b, TILE)
    if recompute:
        # A partial microbatch never opens a larger tile than its full batch.
        free_cells = (TARGET - 1 - 0.30 * n * cap * f / 1e6) / 5.5e-6
        columns = min(columns, int(free_cells // (n * cap)))
        tile = min(tile, int(free_cells // (f + 4)))
    trial = Plan(n, f, b, columns, tile, recompute).balanced()
    if not 0 < trial.peak_gib <= step_schedule.HIGH or min(tile, columns) < 1:
        raise ValueError("unsafe memory forecast")
    return trial
