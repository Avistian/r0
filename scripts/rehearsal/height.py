"""An offline, height-only counterfactual for the rehearsal. No generation or training."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from itertools import batched
from pathlib import Path
from types import SimpleNamespace

from graph_supply import demand, staging
from graph_supply.variable import Group

from . import plan, sizes

VERSION = "height-only-1"
TARGET = dict(A=2000, B=12500, C=35000)


def allocate(histogram, ceiling, target):
    """Preserve the lowest decile including ties. Shift the rest by midrank.

    q + beta*q*(1-q) is monotone on [0,1] when |beta| <= 1.
    The empirical distribution counts tables, so an input can never gain
    sampling weight merely because it needs a smaller batch.
    """
    if not histogram or any(
        type(n) is not int or not 1 <= n <= ceiling or type(b) is not int or b <= 0
        for n, b in histogram.items()
    ):
        raise ValueError("invalid height distribution")
    total = sum(histogram.values())
    frozen = {}
    seen = 0
    for n in sorted(histogram):
        frozen[n] = n
        seen += histogram[n]
        if seen * 10 >= total:
            break
    first = max(frozen)
    ranks = {}
    before = 0
    for n in sorted(histogram.keys() - frozen.keys()):
        ranks[n] = (before + histogram[n] / 2) / (total - seen)
        before += histogram[n]

    def project(beta):
        mapping = frozen.copy()
        for n, q in ranks.items():
            value = first + (ceiling - first) * (q + beta * q * (1 - q))
            mapping[n] = max(n, round(value))
        return mapping

    def mean(mapping):
        return sum(n * histogram[old] for old, n in mapping.items()) / total

    lo, hi = -1.0, 1.0
    if not mean(project(lo)) <= target <= mean(project(hi)):
        raise ValueError("unreachable mean height")
    for _ in range(40):
        trial = (lo + hi) / 2
        if mean(project(trial)) < target:
            lo = trial
        else:
            hi = trial
    out = min((project(lo), project(hi)), key=lambda m: abs(mean(m) - target))
    if abs(mean(out) - target) >= 1:
        raise ValueError("unreachable mean with tied heights")
    return out


def rebatch(case, group, n):
    """Keep the original slot, width and specialist together. Never merge unrelated groups."""
    if type(n) is not int or n < group.rows:
        raise ValueError("decreased input height")
    for slots in batched(group.slots, case.capacity(n, group.width)):
        yield Group(n, group.width, slots)


def queues(windows):
    """Try every one-to-three window link at the configured page depth."""
    if windows[0][0].stage == "A":
        return True
    for i, (case, _) in enumerate(windows):
        for count in range(1, min(3, len(windows) - i) + 1):
            link = windows[i : i + count]
            series = SimpleNamespace(
                cases=[c for c, _ in link],
                groups=[g for _, groups in link for g in groups],
            )
            try:
                staging.layout(case, series)
            except ValueError as exc:
                if str(exc) != "long-stage queue exceeds staging byte budget":
                    raise
                return False
    return True


def summarize(arm, windows):
    stage = windows[0][0].stage
    counts, heights = Counter(), Counter()
    digest = hashlib.sha256()
    for c, groups in windows:
        role = c.role
        if sorted(s for g in groups for s in g.slots) != list(range(c.count)):
            raise ValueError("lost or duplicated source slot")
        digest.update(json.dumps([c.seed, c.count, c.offset]).encode())
        for g in groups:
            n, f, b = g.rows, g.width, len(g.slots)
            cls = bool(role(g.slots[0])[1])
            schedule = c.schedule(g).balanced()
            if b * n * (4 * f + 8) > c.page_bytes:
                raise ValueError("shape too large for a single page")
            digest.update(json.dumps([n, f, g.slots], separators=(",", ":")).encode())
            counts.update(
                tables=b,
                batches=1,
                classifications=cls * b,
                rows=n * b,
                features=f * b,
                cells=n * f * b,
                over_1024=b * (n > 1024),
                over_2048=b * (n > 2048),
                over_4096=b * (n > 4096),
                over_10000=b * (n > 10000),
                over_25000=b * (n > 25000),
                over_50000=b * (n > 50000),
                long_wide=b * (n >= 25000 and f >= 256),
                width_512=b * (f == 512),
                checkpointed=b * schedule.recompute,
            )
            heights[n] += b
            args = n, f, demand.context_size(n), cls, b, schedule.options()["schedule"]
            for profile in (plan.PROFILE, "paper"):
                counts[profile + "_flops"] += 3 * demand.batch_forward_flops(*args, profile=profile)
    return dict(
        arm=arm,
        stage=stage,
        mean_rows=counts["rows"] / counts["tables"],
        median_rows=sizes.median(heights),
        **counts,
        all_chains_fit_pages=queues(windows),
        shape_sha256=digest.hexdigest(),
    )


def inventories(stage):
    before, after = [], []
    heights = Counter()
    for w in plan.selected(stage):
        c = plan.case(w)
        groups = c.series()
        before.append((c, groups))
        for g in groups:
            heights[g.rows] += len(g.slots)
    mapping = allocate(heights, demand.STAGES["ABC".index(stage)], TARGET[stage])
    for c, groups in before:
        after.append((c, [x for g in groups for x in rebatch(c, g, mapping[g.rows])]))
    return before, after


def compare(stage):
    before, after = inventories(stage)
    control = summarize("original", before)
    trial = summarize(VERSION, after)
    for k in ("tables", "features", "width_512", "classifications"):
        if control[k] != trial[k]:
            raise ValueError("height projection changed a control")
    return control, trial


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = [r for s in "ABC" for r in compare(s)]
    with args.out.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
