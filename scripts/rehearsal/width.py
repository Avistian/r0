"""An offline alternative that also widens the tall stages to limit width resets."""

import argparse
import csv
import random
from itertools import batched
from pathlib import Path

from graph_supply.variable import Group

from . import height, plan, ramp

VERSION = "height-and-width-1"
GAIN = dict(A=0, B=40, C=80)


def expand(case, groups):
    """Keep A, and about 25% of B/C groups, at the projected inventory's original width.

    Taper the additive change to zero at 512. Give all slots in a group
    the same dimensions, even if they now require several microbatches.
    """
    base = GAIN[case.stage]
    if base == 0:
        return list(groups)
    rng = random.Random(479321 + case.seed)
    result = []
    for g in groups:
        gain = rng.uniform(0.25, 1.75) * base if rng.random() > 0.25 else 0
        width = g.width + round(gain * (512 - g.width) / 512)
        if not g.width <= width <= 512:
            raise ValueError("invalid width projection")
        for slots in batched(g.slots, case.capacity(g.rows, width)):
            result.append(Group(g.rows, width, slots))
    return result


def compare(stage):
    _, before = height.inventories(stage)
    after = [(c, expand(c, groups)) for c, groups in before]
    for (_, old), (_, new) in zip(before, after, strict=True):
        if [(i, g.rows) for g in old for i in g.slots] != [
            (i, g.rows) for g in new for i in g.slots
        ]:
            raise ValueError("width projection changed a source slot or height")
    summary = height.summarize(VERSION, after)
    return summary, ramp.compare(stage, VERSION, after)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir()
    stages = [compare(stage) for stage in plan.TARGET]
    for name, rows in [
        ("width", [r for r, _ in stages]),
        ("ascending", [x for _, seq in stages for x in seq]),
    ]:
        with (args.out / (name + ".csv")).open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
