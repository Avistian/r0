"""Re-select the candidates without any of the four reserved mechanism cells."""

import argparse
import csv
from collections import Counter
from pathlib import Path

from breadth_audit import load_test
from confirm import digest
from core_audit import fill, role
from effective import RESERVED, partition, validate, write_csv
from numeric_validation import OFFSETS, PAIRS, choose, packet
from robust_report import metrics, save
from transfer_split import split


def rebuild(rows, frozen):
    counts = Counter(
        (r["family"], r["task"], r["width"]) for r in rows if partition(r) == "reserved"
    )
    if [counts[c] for c in RESERVED] != [8, 44, 24, 20]:
        raise ValueError("unexpected held-out population")
    fit = [r for r in rows if partition(r) == "fit"]
    reg = fill(fit, "regression", frozen["core"]["regression"], [])
    choices = {"mix-breadth": split(rows, frozen["plans"]["breadth"])[0]}
    for i, weights in enumerate([[1, 1, 1], *frozen["weights"]]):
        clf = choose(fit, frozen["core"], weights)
        chosen = sorted(clf + reg, key=lambda r: r["address"])
        if Counter(map(role, chosen)) != {0: 504, 1: 96, 2: 408}:
            raise ValueError("quota changed after reservation")
        choices[f"mix-{i}"] = chosen
    return choices


def run(root):
    frozen = packet(root)
    roles = {}
    folder = root / "split"
    folder.mkdir()
    results = []
    for pair in PAIRS:
        panels, raw = load_test(root, pair, frozen["plans"], offsets=OFFSETS)
        rows = raw["breadth"]
        validate(rows)
        for r in rows:
            for field in ("address", "sha256", "identity"):
                if roles.setdefault((field, r[field]), partition(r)) != partition(r):
                    raise ValueError("cross-partition reuse")
        choices = rebuild(rows, frozen)
        prior = {}
        ids = {}
        for name, chosen in choices.items():
            path = root / f"audit-{pair[0]}" / f"{name}-delivery.csv"
            with path.open() as stream:
                prior[name] = {r["identity"] for r in csv.DictReader(stream) if int(r["delivered"])}
            ids[name] = {r["identity"] for r in chosen}
            if (
                len(prior[name]) != 1008
                or len(ids[name]) != 1008
                or any(partition(r) != "fit" or not r["accepted"] for r in chosen)
            ):
                raise ValueError("invalid fit inventory")
        write_csv(
            folder / f"{pair[0]}-roles.csv",
            [
                dict(
                    address=r["address"],
                    identity=r["identity"],
                    source=r["sha256"],
                    role=partition(r),
                    accepted=int(r["accepted"]),
                    **{name: int(r["identity"] in chosen) for name, chosen in ids.items()},
                )
                for r in rows
            ],
        )
        for seed, (a, b) in zip(pair, panels, strict=True):
            scores = metrics(dict(native=b, **choices), a)
            for name in choices:
                report = scores[name]
                results.append(
                    dict(
                        seed=seed,
                        policy=name,
                        replacements=len(prior[name] - ids[name]),
                        held_accepted=sum(
                            r["accepted"] and partition(r) == "reserved" for r in rows
                        ),
                        clf=report["after"]["classification"]["coverage"],
                        reg=report["after"]["regression"]["coverage"],
                        clf10=report["sensitivity"]["classification"]["q10"],
                        reg10=report["sensitivity"]["regression"]["q10"],
                    )
                )
    write_csv(folder / "stability.csv", results)
    save(
        folder / "manifest.json",
        dict(
            files={p.name: digest(p) for p in sorted(folder.glob("*.csv"))},
            cells=RESERVED,
            learner="NOT_RUN",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    run(p.parse_args().root)
