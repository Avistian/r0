"""One fixed redistribution of the nine-wide delivery, paired with the original rule."""

import argparse
from pathlib import Path

import concentrated
from confirm import digest
from crossfit import freeze, training
from exposure import quota
from historical_confirm import delivery
from joint_validation import SIZE, checked, disjoint
from numeric_validation import packet, select
from portfolio import ledger
from reduced_confirm import verify_fit
from report import TASKS
from robust_report import save
from shape_confirm import audit
from shape_decision import assess, read
from single import options

SHA = "037d2309a974b92a810a258d5e4b4c46df8db234703420ec949902845d6522c4"


def split(key, t):
    if tuple(key) != (9, 3, 3, 6, 264) or t not in (0, 1):
        raise ValueError("outside frozen experiment")
    return ((6, 2, 1, 3), (3, 1, 2, 3))[t]


def revised(data, ref, policy):
    result = []
    key = tuple(policy[:-2])
    for task, label in zip(TASKS, policy[-2:], strict=True):
        candidate = options(
            data,
            ref,
            task,
            [key],
            [label],
            allocation=quota,
            wide_priority=concentrated.priority,
            reservations=split,
        ).get((*key, label))
        if not candidate:
            return {}
        result.extend(candidate)
    return dict(primary=sorted(result, key=lambda r: r["address"]))


def locked(o):
    if digest(o / "reduced-lock.json") != SHA:
        raise ValueError("changed lock")
    return freeze(o, reduced=True)


def run(args):
    o, w, j = args.out, args.numeric, args.block
    choice = locked(o)
    offsets, panels, *data = concentrated.inventory(o, w, j)
    ref, files, extra = training(o, w, j, data)
    verify_fit(choice, j, extra)
    if files != choice["reference"]:
        raise ValueError("wrong history")
    regular = checked(o / f"bank{j}", w, j)[2]["breadth"]
    chosen = {"control": select(regular, packet(w))["mix-6"]}
    policy = choice["primary"]
    chosen.update(revised(data, ref, policy))
    original = delivery(data, ref, policy, small=True, shifted=True, focus=True)
    if original:
        chosen["nine"] = original["primary"]
    dest = o / f"paired{j}"
    audit(
        args,
        dest,
        {"primary": [*policy, "split"], "nine": policy},
        chosen,
        regular,
        [r for part in data for r in part],
        offsets,
        panels,
        budget=1200,
        shifted=True,
    )
    if j < 12 and digest(dest / "nine-delivery.csv") != digest(
        o / f"reduced-development{j}/primary-delivery.csv"
    ):
        raise ValueError("original delivery drift")


def decide(o, dest, last):
    choice = locked(o)
    seen = set()
    for j in range(last + 1):
        disjoint(seen, (o / f"bank{j}/hashes").read_text().splitlines(), SIZE)
        for tag in ("wide", "shape"):
            disjoint(seen, [r["sha256"] for r in ledger(o / f"{tag}{j}/probe.jsonl")], 120)
        if (j < 12 or j >= 48) and not (o / f"paired{j}/done").exists():
            raise ValueError("unfinished block")
    result = dict(original_lock=SHA, distinct_sources=len(seen))
    for name in ("primary", "nine"):
        policy = [*choice["primary"], "split"] if name == "primary" else list(choice["primary"])
        stats = []
        for j in range(12):
            folder = o / f"paired{j}"
            if read(folder / "choices.json")["policies"][name] != policy:
                raise ValueError("changed development policy")
            stats.append(read(folder / "stats.json").get(name, {}))
        current = dict(
            primary=policy,
            all_pass=all(s.get("pass", False) for s in stats),
            quality=all(s.get("et", 0) >= 0.90 and s.get("weak", 1) <= 0.03 for s in stats),
        )
        result[name] = dict(
            **current,
            six_reference=assess(o, current, range(48, 51), 3, "paired", name=name),
            full=assess(o, current, range(48, last + 1), 16, "paired", name=name),
        )
    save(dest, result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("numeric", type=Path)
    p.add_argument("block", type=int, choices=[*range(12), *range(48, 64)])
    p.add_argument("cache", type=Path)
    p.add_argument("openml", type=Path)
    p.add_argument("paths", nargs=3, type=Path)
    p.add_argument("--decision", type=Path)
    args = p.parse_args()
    if args.decision:
        if args.block not in (50, 63):
            p.error("expected 50 or 63")
        decide(args.out, args.decision, args.block)
    else:
        run(args)
