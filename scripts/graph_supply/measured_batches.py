"""Use the two A100 checkpoint calibrations in variable-shape training.

New policy IDs prevent historical receipts from acquiring these decisions.
All partial batches fit the retained-activation envelope. The previous
measured shape law, actual dimensions and per-stage role functions remain.
"""

from dataclasses import asdict

from . import step_schedule, variable
from . import variable_pool as pool

VERSION = "graph-supply-measured-first-block-v1"


class _Batches:
    batch_version = VERSION

    def capacity(self, n, f):
        base = super().capacity(n, f)
        plan = step_schedule.first_block(n, f)
        return plan.batch if plan else base

    def schedule(self, group):
        n, f, b = group.rows, group.width, len(group.slots)
        if not 1 <= b <= self.capacity(n, f):
            raise ValueError("outside measured batch capacity")
        plan = step_schedule.first_block(n, f)
        if plan and b == plan.batch:
            return plan
        return super().schedule(group)


class Early(_Batches, pool.Extended):
    # Both new 4k shapes fit exactly 16 MiB of FP32 features. At batch
    # four the labels additionally need 128 KiB of int64 storage.
    page_bytes = pool.MEASURED_PAGE

    def series(self):
        return variable.grouped(self.recipe, self.count, self.seed, 4096, self.role, self.capacity)


class Screened(Early, pool.Screened):
    pass


class Late(_Batches, pool.Tall):
    pass


class Balanced(_Batches, pool.BalancedTall):
    @property
    def rare_width(self):
        # A long refusal sequence can hold the entire B window open.
        # Only reorder unopened work within already allocated pages.
        return 96 if self.stage == "B" and self.pages == 128 else 0


def apply(case):
    if isinstance(case, pool.BalancedTall):
        return Balanced(**asdict(case))
    if isinstance(case, pool.Tall):
        return Late(**asdict(case))
    if isinstance(case, pool.Screened):
        return Screened(**asdict(case))
    if isinstance(case, pool.Extended):
        return Early(**asdict(case))
    raise ValueError("unexpected training window")
