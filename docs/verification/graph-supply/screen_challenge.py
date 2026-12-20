"""Audit mask-cycle shortcut persistence after admission with four different permutations.

Use the same labelled supports. No model evaluation, reserved query labels or reranking.
"""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from graph_supply_audit import contexts, shortcuts
from graph_supply_audit import quality_cycle as cycle


def check(x, y, k, cats, support, slot):
    if k not in (0, 2):
        return dict(count=0, confirmed=0, null=0, two_level=0)
    scores = []
    for i in range(4):
        # The key does not depend on measurements, trial, candidate address or class.
        key = hashlib.sha256(f"paired-shortcut-1:{slot}:{i}".encode()).hexdigest()
        scores.append(shortcuts.inspect(x, y, k, cats, key=key, slot=slot, support=support))
    return dict(
        count=sum(r["simple"] for r in scores),
        confirmed=sum(r["confirmed"] for r in scores),
        null=sum(r["shuffled"] is not None and r["shuffled"] >= 0.8 for r in scores),
        two_level=sum(r["two_level"] for r in scores),
    )


def challenge(root, bank, out):
    out.mkdir()
    for pop, folder, trace, previous in (
        ("original", "qaCtx1", "cpuM6", "signal1"),
        ("screened", "qaCtxScreened", "screened1", "signal2"),
    ):
        data = root / folder
        path = root / trace / "supply.jsonl.gz"
        [receipt] = csv.DictReader((root / previous / "signal-receipt.csv").open())
        reference = root / previous / "signal.jsonl"
        if (
            contexts.digest(reference) != receipt["results"]
            or contexts.digest(path) != receipt["trace"]
            or contexts.digest(data / "groups.jsonl") != receipt["contexts"]
        ):
            raise ValueError("unmatched reference receipt")
        prior = {r["slot"]: r for r in map(json.loads, reference.open())}
        entries = cycle.pairs(bank, data, path)
        with (out / (pop + ".jsonl")).open("x") as f:
            for index, (slot, x, y, cats, r, item) in enumerate(entries, 1):
                k = r["classes"]
                old = prior.pop(slot)
                actual = (k, len(y), r["address"], item[0]["identity"])
                expected = tuple(old[g] for g in ("classes", "support", "address", "archived_id"))
                if expected != actual:
                    raise ValueError((expected, actual))
                keys = dict(slot=slot, k=k, support=len(y), source=item[0]["identity"])
                result = check(x, y, k, cats, len(y), slot)
                print(json.dumps(dict(**keys, arm=pop, **result)), file=f)
                if pop == "original":
                    if k in (0, 2):
                        a, b, schema, _ = cycle.archived(bank, item)
                        ref = check(a, b, k, schema, len(y), slot)
                    else:
                        ref = result
                    print(json.dumps(dict(**keys, arm="archive", **ref)), file=f)
                if index % 500 == 0:
                    print(pop, index, flush=True)
        if prior:
            raise ValueError("unseen supports")
    values = defaultdict(dict)
    for source in ("original", "screened"):
        for r in map(json.loads, (out / (source + ".jsonl")).open()):
            k = r["slot"]
            if k in values[r["arm"]]:
                raise ValueError("duplicate")
            values[r["arm"]][k] = r
    for i in range(10000):
        if (
            len(set((arm[i]["k"], arm[i]["support"], arm[i]["source"]) for arm in values.values()))
            != 1
        ):
            raise ValueError("unpaired supports")
    counts = []
    for arm, vals in values.items():
        binary = [r for r in vals.values() if r["k"] == 2]
        reg = [r for r in vals.values() if r["k"] == 0]
        for metric in ("count", "confirmed", "null", "two_level"):
            series = reg if metric == "two_level" else binary
            levels = Counter(r[metric] for r in series)
            counts.append(
                dict(
                    population=arm,
                    metric=metric,
                    tables=len(series),
                    **{f"times_{i}": levels[i] for i in range(5)},
                    affected=len(series) - levels[0],
                    majority=levels[3] + levels[4],
                    mean_per_split=sum(k * n for k, n in levels.items()) / 4,
                )
            )
    with (out / "permutations.csv").open("x") as f:
        csvout = csv.DictWriter(f, fieldnames=list(counts[0]), lineterminator="\n")
        csvout.writeheader()
        csvout.writerows(counts)
    print("verified", len(values), [len(r) for r in values.values()])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Local audit directory")
    parser.add_argument("--bank", type=Path, required=True, help="Archived #367 selection")
    parser.add_argument("--out", type=Path, required=True, help="Fresh output directory")
    challenge(**vars(parser.parse_args()))
