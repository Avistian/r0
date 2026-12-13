"""Reconstruct feature interactions in the historical ranking, including wide supplements."""

import argparse
import csv
import json
from pathlib import Path

import concentrated
import stratified
from dense import inventory
from interaction_report import summarize
from interactions import probe
from joint_interactions import reconstruct, sample
from report import TASKS
from response import native
from robust_draws import curved
from robust_report import save
from shape_confirm import result_directory
from shape_joint import shaped
from wide_joint import WIDTHS
from width_draw import replay

from r0.modules.generation import TrainingMixture


def delivered(rows, entries):
    result = []
    for row, line in zip(rows, entries, strict=True):
        if (row["address"], row["identity"], int(row["accepted"])) != (
            int(line["address"]),
            line["identity"],
            int(line["accepted"]),
        ) or line["delivered"] not in ("0", "1"):
            raise ValueError("unmatched delivery ledger")
        if line["delivered"] == "1":
            if not row["accepted"]:
                raise ValueError("rejected delivery")
            result.append(row)
    return result


def supplement(o, j, row, wide):
    i = row["address"]
    if wide:
        info, table = replay(
            (o / f"wide{j}", i, row["family"], row["setting"]),
            widths=WIDTHS,
            classes=row.get("requested_classes"),
        )
    else:
        info, x, y = native(o / f"shape{j}", i)
        x = shaped(x, i, row["operation"])
        y = curved(x, y, i, row["family"])
        table = TrainingMixture("reference", core="official").observe(i, x, y)
    if info["sha256"] != row["sha256"] or table.identity != row["identity"] or not table.accepted:
        raise ValueError("different supplemental task")
    return probe(table.x, table.y, table.context, row["task"] == "classification")


def routed(bank, row):
    i = row["address"]
    info, x, y = native(bank, i)
    target = y if row["operation"] == "native" else curved(x, y, i, row["family"])
    table = TrainingMixture("reference", core="official").observe(i, x, target)
    if info["sha256"] != row["sha256"] or table.identity != row["identity"] or not table.accepted:
        raise ValueError("unmatched routed task")
    return probe(table.x, table.y, table.context, row["task"] == "classification")


def run(o, w, j, *, locked_development=False, balanced=False, focus=False, reduced=False):
    focus = focus or reduced
    balanced = balanced or focus
    folder = o / (f"history-pilot{j}" if j < 12 else f"history{j}")
    if locked_development:
        if j >= 12:
            raise ValueError("reserved inventory")
        folder = o / f"history-development{j}"
    if balanced:
        if j < 12 and not locked_development:
            raise ValueError("balanced has no pilot")
        folder = result_directory(
            o, "balanced-development" if locked_development else "balanced", j
        )
    if focus:
        folder = o / (f"concentrated-development{j}" if locked_development else f"concentrated{j}")
    if reduced:
        from crossfit import fit_blocks

        fit_blocks(j)
        folder = o / (f"reduced-development{j}" if locked_development else f"reduced{j}")
    bank = o / f"bank{j}"
    cache = bank / "interactions"
    stats = json.loads((folder / "stats.json").read_bytes())
    if "primary" not in stats:
        save(folder / "interactions.json", dict(unavailable=True))
        return
    _, _, base, wide, shape = (
        concentrated.inventory if focus else stratified.inventory if balanced else inventory
    )(o, w, j)
    regular = {r["identity"] for r in base}
    wider = {r["identity"] for r in wide}
    with (folder / "primary-delivery.csv").open() as stream:
        chosen = delivered(base + wide + shape, csv.DictReader(stream))
    if len(chosen) != 1008:
        raise ValueError("short delivery")
    plan = json.loads((bank / "frozen.json").read_bytes())["plans"]["breadth"]
    rows = []
    for r in sample(chosen):
        identity = r["identity"]
        if balanced and identity in regular:
            scores = routed(bank, r)
        elif identity in regular:
            path = cache / f"{identity}.json"
            scores = json.loads(path.read_bytes()) if path.exists() else reconstruct(bank, r, plan)
        else:
            scores = supplement(o, j, r, identity in wider)
        rows.append(
            dict(
                identity=identity,
                address=r["address"],
                family=r["family"],
                task=r["task"],
                width=r["features"]["width"],
                operation=r["operation"],
                **scores,
            )
        )
    if len({r["identity"] for r in rows}) != 192:
        raise ValueError("duplicate sampled identity")
    results = {t: summarize([r for r in rows if r["task"] == t]) for t in TASKS}
    save(folder / "interactions.json", dict(samples=rows, summary=results))
    print(j, [results[t]["median"] for t in TASKS], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("numeric", type=Path)
    p.add_argument("block", type=int, choices=range(48))
    p.add_argument("--locked-development", action="store_true")
    variant = p.add_mutually_exclusive_group()
    variant.add_argument("--balanced", action="store_true")
    variant.add_argument("--concentrated", action="store_true")
    variant.add_argument("--reduced", action="store_true")
    args = p.parse_args()
    run(
        args.out,
        args.numeric,
        args.block,
        locked_development=args.locked_development,
        balanced=args.balanced,
        focus=args.concentrated,
        reduced=args.reduced,
    )
