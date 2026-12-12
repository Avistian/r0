"""Synthetic-only discovery of unequal catalogue weights and source vs argmax decisions."""

import argparse
import json
from pathlib import Path

import numpy as np
from catalog import validate
from confirm import digest
from portfolio import extra, ledger
from report import TASKS, summary

MASSES = (6, 12, 18, 24)
MODES = ("argmax", "source")


def masks(base, anchor, groups, behavior):
    result = {k: 0 for k in groups}
    for task in TASKS:
        hits = extra(anchor, base, groups, task, behavior)
        for key, pairs in hits.items():
            for kind, i in pairs:
                result[key] |= 1 << (i + 1200 * TASKS.index(kind))
    return result


def search(original, hard, prior, out):
    base = ledger(prior / "diverse.jsonl")
    anchor = ledger(prior / "anchor.jsonl")
    inputs = {"argmax": ledger(hard), "source": ledger(original)}
    for rows in inputs.values():
        validate(rows, 366)
    names = sorted({r["family"] for r in inputs["argmax"]})
    groups = {
        (f, k): [r for r in rows if r["family"] == f] for k, rows in inputs.items() for f in names
    }
    stats = {key: summary(group) for key, group in groups.items()}
    features = masks(base, anchor, groups, False)
    behavior = masks(base, anchor, groups, True)
    base_stats = summary(base)
    output = {}
    rng = np.random.default_rng(36650)
    out.mkdir(parents=True)
    for mass in MASSES:
        candidates = []
        with (out / f"trial{mass}.jsonl").open("x") as stream:
            for _ in range(4096):
                distinct = int(rng.integers((mass + 1) // 2, mass + 1))
                ids = rng.choice(len(names), size=distinct, replace=False)
                modes = rng.choice(MODES, size=distinct, p=[0.75, 0.25])
                plan = [
                    (names[j], str(mode), 1 + int(pos < mass - distinct))
                    for pos, (j, mode) in enumerate(zip(ids, modes, strict=True))
                ]
                passes = base_stats["clf_pass"] * (1 - mass / 100)
                weak = base_stats["weak"] * (1 - mass / 100)
                failed = 0
                seconds = 0
                xmask = ymask = 0
                for f, mode, w in plan:
                    s = stats[f, mode]
                    passes += s["clf_pass"] * w / 2
                    weak += s["weak"] * w / 2
                    failed += s["failures"] * w / 2
                    seconds += s["worker_s"] * w / 2
                    xmask |= features[f, mode]
                    ymask |= behavior[f, mode]
                # Conservative rejection budget, plus distinct synthetic gains per unit cost.
                loss = max(0, 720 - passes) + max(0, weak + failed - 24)
                gain = ymask.bit_count() + 2 * xmask.bit_count()
                value = gain - 2 * weak - 3 * failed - 0.15 * seconds
                item = dict(
                    weights=plan,
                    estimated_pass=passes,
                    estimated_weak=weak,
                    estimated_failures=failed,
                    seconds=seconds,
                    feature_gain=xmask.bit_count(),
                    probe_gain=ymask.bit_count(),
                    loss=loss,
                    value=value,
                )
                print(json.dumps(item), file=stream)
                candidates.append(item)
        output[f"weighted{mass}"] = max(candidates, key=lambda r: (-r["loss"], r["value"]))
    output["frozen"] = dict(
        seed=36650,
        offset=10800,
        slot_seed=36641,
        control=digest(original),
        argmax=digest(hard),
        anchor=digest(prior / "anchor.jsonl"),
        base=digest(prior / "diverse.jsonl"),
    )
    (out / "weights.json").write_text(json.dumps(output, indent=1) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("original", "hard", "prior", "out"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    search(args.original, args.hard, args.prior, args.out)
