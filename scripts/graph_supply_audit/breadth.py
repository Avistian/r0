"""Descriptive coverage of fresh tables versus the signed #367 selection.

Use only source manifests and generated proposal records. Standardize
categorical prevalence to the six sources and four context width bands.
These frequencies cannot establish learnability, causal effects or parity.
"""

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from graph_supply import observation as policy

from . import observation, report, soak


@dataclass(frozen=True)
class Table:
    arm: str
    classes: int
    width: int
    categorical: int

    def __post_init__(self):
        if not (1 <= self.width <= 512 and 0 <= self.categorical <= self.width):
            raise ValueError("invalid width or categorical count")

    def labels(self):
        yield ("all", "all")
        yield ("source", self.arm)
        task = "regression" if not self.classes else "binary" if self.classes == 2 else "multiclass"
        yield ("task", task)
        yield ("band", ("1-4", "5-24", "25-64", "65-512")[self.band])

    @property
    def band(self):
        return bisect_left((4, 24, 64), self.width)


def tally(items):
    counts = defaultdict(Counter)
    for t in items:
        stats = dict(
            tables=1,
            categorical=int(t.categorical > 0),
            narrow=int(t.width <= 4),
            wide=int(t.width > 64),
            columns=t.width,
            categorical_columns=t.categorical,
            all_categorical=int(t.width == t.categorical),
        )
        for tag in t.labels():
            counts[tag].update(stats)
    return counts


def profile(frozen, proposed):
    records = []
    cells = defaultdict(Counter)
    for label, data in (("frozen", frozen), ("proposed", proposed)):
        grouped = tally(data)
        for (section, value), metrics in sorted(grouped.items()):
            records.append(dict(population=label, section=section, value=value, **metrics))
        for t in data:
            c = cells[t.arm, t.band]
            c[label] += 1
            c[label + "-typed"] += int(t.categorical > 0)
    weights = []
    for (arm, band), c in sorted(cells.items()):
        if not c["proposed"]:
            raise ValueError(f"missing proposed coverage in {arm} band {band}")
        weights.append(
            dict(
                arm=arm,
                band=band,
                reference=c["frozen"],
                reference_categorical=c["frozen-typed"],
                proposed=c["proposed"],
                proposed_categorical=c["proposed-typed"],
                standardized_count=c["frozen"] * c["proposed-typed"] / c["proposed"],
            )
        )
    return records, weights


def archived(root):
    for _, arm, base, _ in observation.reference(root):
        if arm in observation.BANK_INPUTS:
            arm = "supplement"
        elif arm == "equal-weight":
            arm = "equal"
        yield Table(arm, base["classes"], int(base["features"]["width"]), base["categorical"])


def delivered(path):
    # Recheck address grants, accepted quotas, masks, reasons and delivery order first.
    with TemporaryDirectory() as work:
        soak.audit(soak.cycle(policy.RECIPE, 2, 96), path, Path(work))
    for r in soak.stream(path):
        if r["section"] == "attempt" and r["status"] == "accepted":
            yield Table(r.get("mask_group", r["group"]), r["classes"], r["width"], r["categories"])


def build(root, trace, out):
    frozen, proposed = list(archived(root)), list(delivered(trace))
    if len(frozen) != 10000 or len(proposed) != 10000:
        raise ValueError("incomplete cycle")
    rows, weights = profile(frozen, proposed)
    out.mkdir(exist_ok=False, parents=True)
    report._write(out, "categorical-coverage", rows)
    report._write(out, "width-standardization", weights)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "trace", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    build(args.root, args.trace, args.out)
