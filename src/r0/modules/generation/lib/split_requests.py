"""Address schedule for paired inventories, including explicit external source provenance."""

from dataclasses import dataclass

import numpy as np

RECIPE = "e1feb6564b924bcb94a39b8fa75eb656c872f22059505921deffab4a2fcb8d3f"
FAMILIES = (
    "graph-augmented",
    "additive",
    "quadratic",
    "periodic",
    "soft-routing",
    "partition",
    "factor",
)
WIDTHS = (8, 16, 32, 64)
WIDE_WIDTHS = (96, 192, 384, 512)
# Fixed supplemental slots and family indices after the incumbent's seeded permutation.
WIDE_SLOTS = (
    (0, 0),
    (1, 4),
    (2, 0),
    (4, 4),
    (5, 0),
    (8, 4),
    (11, 0),
    (12, 4),
    (13, 0),
    (16, 0),
    (17, 3),
    (20, 0),
    (21, 0),
    (24, 1),
    (28, 4),
    (32, 4),
    (36, 0),
    (40, 0),
    (44, 4),
    (48, 6),
    (52, 0),
    (56, 0),
    (96, 0),
    (108, 0),
)
SEED = 3660000


@dataclass(frozen=True)
class SplitRequest:
    """One graph_scm CPU request. Width is the requested upper bound on active columns."""

    address: int
    width: int
    family: str | None = None
    shape: str = "ordinary"
    source: str = "0dbff3ec8fc68c123c87af77b0ea8b25cd2d23f3"
    archive_sha256: str = "468df4deffffb6f386d16915a989dee93acd9f3373262a5ddf6927ca59952831"

    @property
    def seed(self) -> int:
        return SEED + self.address

    @property
    def classification(self) -> bool:
        return self.address % 3 != 0


def requests(block: int) -> tuple[SplitRequest, ...]:
    if type(block) is not int or block < 48:
        raise ValueError("invalid revised split block")
    if block < 64:
        # Keep the original paired addresses for exact reconstruction.
        start = 720000 + 7200 * (block - 48)
        wide = 600000 + 120 * block
        shapes = 650400 + 120 * block
    else:
        # New blocks occupy disjoint 7200-address ranges beyond all research banks.
        start = 3600000 + 7200 * (block - 64)
        if SEED + start + 7199 >= 2**32:
            raise ValueError("block outside upstream seed range")
        wide, shapes = start, start + 120
    pool = [start + offset + i for offset in (2400, 6000) for i in range(1200)]
    chosen: list[int] = []
    for task, count in enumerate((198, 90)):
        order = np.random.default_rng([37208 + task, block]).permutation(
            [i for i in pool if (i % 3 == 0) == bool(task)]
        )
        for width in range(4):
            chosen.extend(int(i) for i in order[order % 4 == width][:count])
    plan = [SplitRequest(i, WIDTHS[i % 4]) for i in sorted(chosen)]
    for slot, family in WIDE_SLOTS:
        i = wide + slot
        plan.append(SplitRequest(i, WIDE_WIDTHS[i % 4], FAMILIES[family], "wide"))
    for slot in range(24):
        i = shapes + slot
        mode = ("narrow", "masked", "tail", "masked", "tail")[slot // 3 % 5]
        family = FAMILIES[1 + (slot // 3 + slot % 3) % 6]
        plan.append(SplitRequest(i, WIDTHS[i % 4], family, mode))
    return tuple(plan)
