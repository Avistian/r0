"""Re-select the fit inventory after removing entire transfer cells before ranking."""

import argparse
import json
from pathlib import Path

from breadth_audit import FRESH, TASKS, build, load_test
from breadth_screen import matrix, order
from confirm import digest
from effective import RESERVED, partition, validate, write_csv
from robust_report import metrics, save


def split(rows, plan):
    excluded = [r for r in rows if partition(r) == "reserved"]
    fit = [r for r in rows if partition(r) == "fit"]
    if {(r["family"], r["task"], r["width"]) for r in excluded} != set(RESERVED):
        raise ValueError("missing reserved cell")
    selected = []
    for t, m in zip(TASKS, (2, 1), strict=True):
        *_, k, n = plan[t]
        count = n * m // 3
        pool = sorted(
            [r for r in fit if r["accepted"] and r["task"] == t], key=lambda r: r["address"]
        )
        if len(pool) < count:
            raise ValueError("insufficient fit candidates")
        selected.extend(
            dict(pool[j], delivered=True)
            for j in order(matrix(pool, False), "relative", neighbors=k)[:count]
        )
    selected.sort(key=lambda r: r["address"])
    return selected, [dict(r, delivered=False) for r in excluded]


def replay(root, out):
    freeze = root / "frozen.json"
    plans = json.loads(freeze.read_bytes())["plans"]
    out.mkdir()
    roles = {}
    files = {}
    for pair in FRESH:
        panels, raw = load_test(root, pair, plans)
        folder = out / str(pair[0])
        folder.mkdir()
        counts = {}
        variants = {}
        for name, plan in plans.items():
            previous, records = build(raw[name], plan)
            validate(records)
            fit, held = split(records, plan)
            chosen = {r["identity"] for r in fit}
            if len(chosen) != len(previous) or any(partition(r) != "fit" for r in fit):
                raise ValueError("invalid transfer inventory")
            reserved = [r for r in held if r["accepted"]]
            for r in records:
                for key in ("address", "sha256", "identity"):
                    if roles.setdefault((key, r[key]), partition(r)) != partition(r):
                        raise ValueError("cross-partition reuse")
            counts[name] = dict(
                proposed=len(records),
                reserved_proposals=len(held),
                reserved_accepted=len(reserved),
                fit_selected=len(fit),
                replacements=sum(r["identity"] not in chosen for r in previous),
                reserved_cells=[
                    sum((r["family"], r["task"], r["width"]) == cell for r in reserved)
                    for cell in RESERVED
                ],
            )
            variants[name] = fit
            write_csv(
                folder / f"{name}.csv",
                [
                    dict(
                        address=r["address"],
                        identity=r["identity"],
                        source=r["sha256"],
                        role=partition(r),
                        accepted=int(r["accepted"]),
                        fit_selected=int(r["identity"] in chosen),
                    )
                    for r in records
                ],
            )
        save(folder / "counts.json", counts)
        for seed, (a, b) in zip(pair, panels, strict=True):
            result = metrics(dict(native=b, **variants), a)
            save(
                folder / f"{seed}.json",
                {
                    k: dict(after=v["after"], sensitivity=v["sensitivity"])
                    for k, v in result.items()
                },
            )
        for item in folder.iterdir():
            files[str(item.relative_to(out))] = digest(item)
    save(out / "manifest.json", dict(files=files, frozen=digest(freeze), reserved=RESERVED))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    replay(args.root, args.out)
