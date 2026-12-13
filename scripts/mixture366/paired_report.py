"""Summarize paired results with one independent draw inventory per block."""

import argparse
import csv
from collections import Counter
from pathlib import Path
from statistics import mean

from confirm import digest
from effective import write_csv
from interaction_report import summarize
from joint_validation import partition
from matched_widths import metrics, read
from report import TASKS
from robust_report import save


def csv_rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def changes(first, second):
    def sets(rows):
        if len(rows) != 1200 or len({int(r["address"]) for r in rows}) != 1200:
            raise ValueError("short proposal ledger")
        proposals = {(int(r["address"]), r["identity"], int(r["accepted"])) for r in rows}
        chosen = {r["identity"] for r in rows if int(r["delivered"])}
        if len(chosen) != 1008:
            raise ValueError("short delivery")
        return proposals, chosen

    left, a = sets(first)
    right, b = sets(second)
    if left != right:
        raise ValueError("different proposals")
    return len(a - b)


def run(o, out, ids):
    summary = []
    inventory = []
    pairs = []
    files = {}
    for j in ids:
        d = o / f"paired{j}"
        if not (d / "done").exists() or read(d / "choices.json")["unavailable"]:
            raise ValueError("incomplete paired comparison")
        changed = changes(*(csv_rows(d / f"{k}-delivery.csv") for k in ("primary", "nine")))
        pairs.append(dict(block=j, replaced=changed, retained=1008 - changed))
        for p in d.iterdir():
            if p.suffix in (".csv", ".json"):
                files[str(p.relative_to(o))] = digest(p)
    out.mkdir()
    write_csv(out / "changes.csv", pairs)
    for k in ("primary", "nine", "control", "native"):
        rows = []
        samples = []
        shares = {}
        direct = []
        for j in ids:
            d = o / f"paired{j}"
            if k in ("primary", "nine"):
                audit = read(d / "interactions.json")[k]["samples"]
                if len({r["identity"] for r in audit}) != 192:
                    raise ValueError("short probes")
                samples.extend(audit)
                recount = csv_rows(d / f"{k}-direct.csv")
                if {(int(r["seed"]), r["task"]) for r in recount} != {
                    (s, t) for s in partition(j)[1] for t in TASKS
                } or len(recount) != 4:
                    raise ValueError("incomplete recount")
                direct.extend(recount)
            if k != "native":
                s = read(d / "stats.json")[k]
                inventory.append(
                    dict(
                        name=k,
                        block=j,
                        **{
                            f: s["counts"][f]
                            for f in (
                                "attempts",
                                "accepted",
                                "delivered",
                                "clf",
                                "clf_pass",
                                "weak",
                            )
                        },
                        **{
                            f: s[f]
                            for f in (
                                "pass",
                                "wide",
                                "narrow",
                                "masked",
                                "pairs",
                                "hard",
                                "useful",
                                "native_median_s",
                            )
                        },
                    )
                )
                for r in csv_rows(d / f"{k}-family.csv"):
                    counter = shares.setdefault((r["family"], r["task"]), Counter())
                    counter.update(
                        {
                            f: int(r[f])
                            for f in ("attempts", "accepted", "delivered", "clf_pass", "weak")
                        }
                    )
            for seed in partition(j)[1]:
                r = metrics(
                    *(read(d / f"{seed}{suffix}.json") for suffix in ("", "-real20", "-refined")), k
                )
                rows.append(dict(block=j, seed=seed, **r))
        if shares:
            write_csv(
                out / f"{k}-families.csv",
                [dict(family=f, task=t, **counts) for (f, t), counts in sorted(shares.items())],
            )
        if samples:
            write_csv(out / f"{k}-direct.csv", direct)
            write_csv(
                out / f"{k}-probes.csv",
                [dict(task=t, **summarize([r for r in samples if r["task"] == t])) for t in TASKS],
            )
        write_csv(out / f"{k}-panels.csv", rows)
        stats = {}
        for field in rows[0]:
            if field in ("seed", "block"):
                continue
            reduce = min if field in ("clf", "reg", "clf_q10", "reg_q10") else mean
            stats[field] = round(reduce(r[field] for r in rows), 7)
        passes = sum(
            min(r["clf"], r["clf_q10"]) >= 0.85 and min(r["reg"], r["reg_q10"]) >= 0.80
            for r in rows
        )
        summary.append(dict(name=k, panels=len(rows), coverage_passes=passes, **stats))
    write_csv(out / "inventories.csv", inventory)
    write_csv(out / "summary.csv", summary)
    save(out / "sources.json", files)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--development", action="store_true")
    args = p.parse_args()
    run(args.root, args.out, range(12) if args.development else range(48, 64))
