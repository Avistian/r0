"""Show the first jointly modified synthetic example with at least three input levels."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from check_treatments import check_categories, check_targets
from context_study import read
from mixture367 import nominal, tabicl_train
from mixture367.mixture_schedule import digest


def sample(pool, run, audit):
    plan = read(run / "schedule.json")
    if digest(plan) != audit["schedules"]["combined"]:
        raise ValueError("unrecognized synthetic input schedule")
    for pos, row in enumerate(plan["training"]):
        if row["block"] not in range(86, 94):
            raise ValueError("expected only synthetic training rows")
        x, y = tabicl_train.sample(pool, row, plan["context"], plan["queries"])
        z, targets = nominal.binary_task(x, y, pos)
        if z is x:
            continue
        revised, final = nominal.training_view(x, y, pos, plan)
        check_targets(x, y, z, targets)
        check_categories(z, revised)
        if targets != final or revised.context_targets != z.context_targets:
            raise ValueError("categorical conversion changed a training target")
        changed = [j for j, f in enumerate(x.features) if f != revised.features[j]]
        for j in changed:
            keep = np.flatnonzero(x.tags[: x.context_count, j] == 1)
            cells = Counter(
                (float(x.values[i, j]), revised.strings[int(revised.values[i, j])]) for i in keep
            )
            if len(cells) < 3:
                continue
            groups = Counter(zip(x.context_targets, z.context_targets, strict=True))
            return dict(
                seed=audit["seed"],
                slot=pos + 1,
                identity=row["identity"],
                source=row["arm"],
                context=x.context_count,
                queries=len(y),
                features=len(x.features),
                converted_columns=len(changed),
                column=j + 1,
                mapping=[dict(value=a, token=b, count=n) for (a, b), n in sorted(cells.items())],
                groups=[dict(label=a, group=b, count=n) for (a, b), n in sorted(groups.items())],
            )
    raise ValueError("no qualifying observation")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cases = []
    for letter in "ab":
        folder = args.root.parent / f"paper-v2-combined-{letter}"
        counts = read(args.root / f"treatments-{letter}.json")
        cases.append(sample(args.pool, folder, counts))
    with args.out.open("x") as stream:
        print(json.dumps(cases, allow_nan=False, indent=2), file=stream)
