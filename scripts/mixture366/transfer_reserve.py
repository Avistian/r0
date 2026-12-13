"""Generate one prespecified substitution per held proposal and independent transfer tasks."""

import argparse
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import concentrated
from confirm import digest
from effective import RESERVED, partition, validate
from paired_transfer import ROOT
from response import native
from robust_draws import curved
from robust_report import save
from screen import observation
from shape_joint import shaped
from upstream import ARCHIVE, PIN, install, produce

from r0.modules.generation import TrainingMixture

WIDTHS = (8, 16, 32, 64)
ALTERNATE = {8: 16, 16: 32, 32: 16, 64: 32}


def address(base, slot, task, width):
    start = base + 12 * slot
    return next(
        i
        for i in range(start, start + 12)
        if (i % 3 == 0) == (task == "regression") and WIDTHS[i % 4] == width
    )


def replacement(j, k, t, w):
    if j not in range(48, 64) or k not in range(1200):
        raise ValueError("outside frozen slots")
    return address(1200000, (j - 48) * 1200 + k, t, ALTERNATE[w])


def holdouts():
    return [
        (address(1500000, 64 * k + n, t, w), f, t, w)
        for k, (f, t, w) in enumerate(RESERVED)
        for n in range(64)
    ]


def substitute(parts, rows):
    lookup = {r["replaces"]: r for r in rows}
    if len(lookup) != len(rows):
        raise ValueError("duplicate substitution")
    result = []
    for part in parts:
        group = []
        for r in part:
            if partition(r) == "reserved":
                x = lookup.pop(r["address"], None)
                if (
                    x is None
                    or any(x[k] != r[k] for k in ("operation", "family", "task"))
                    or x["width"] != ALTERNATE[r["width"]]
                    or any(x[k] == r[k] for k in ("address", "sha256", "identity"))
                ):
                    raise ValueError("invalid substitution")
                r = x
            group.append(r)
        result.append(group)
    if lookup:
        raise ValueError("unexpected substitution")
    validate([r for part in result for r in part])
    return result


def plans(o):
    result = {}
    for j in range(48, 64):
        slots = []
        rows = [r for part in concentrated.load(o, j) for r in part]
        for k, r in enumerate(rows):
            if partition(r) == "reserved":
                i = replacement(j, k, r["task"], r["width"])
                slots.append((i, r["family"], r["operation"], r["address"]))
        result[str(j)] = slots
    result["transfer"] = [(i, f, "curved", None) for i, f, _, _ in holdouts()]
    ids = [i for batch in result.values() for i, *_ in batch]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate address")
    return result


def generate(job):
    out, (i, f, op, old) = job
    produce((out / "native", i))
    start = time.monotonic()
    info, x, y = native(out, i)
    if op in ("tail", "narrow", "masked"):
        x = shaped(x, i, op)
    elif op != "curved":
        raise ValueError("unexpected held operation")
    table = TrainingMixture("reference", core="official").observe(i, x, curved(x, y, i, f))
    row = observation(info, table, i, f, 0, start)
    row.update(operation=op, replaces=old)
    if (partition(row) == "reserved") != (old is None):
        raise ValueError("wrong partition")
    return row


def verify(o, w, out, choice):
    from portfolio import ledger

    receipt = json.loads((out / "receipt.json").read_bytes())
    plan = plans(o)
    if digest(out / "plan.json") != receipt["plan"] or json.loads(
        (out / "plan.json").read_bytes()
    ) != json.loads(
        json.dumps(
            dict(jobs=plan, source=PIN, archive=ARCHIVE, recipe=digest(ROOT / "recipe.json"))
        )
    ):
        raise ValueError("changed plan")
    existing = set()
    for j in range(64):
        existing.update((o / f"bank{j}/hashes").read_text().splitlines())
        for tag in ("shape", "wide"):
            existing.update(r["sha256"] for r in ledger(o / f"{tag}{j}/probe.jsonl"))
    for name in choice["reference"]:
        existing.update(r["sha256"] for r in ledger(w / name))
    result = {}
    for name, jobs in plan.items():
        path = out / f"{name}.jsonl"
        if digest(path) != receipt["files"][path.name]:
            raise ValueError("changed reserve source")
        rows = ledger(path)
        if [(r["address"], r["family"], r["operation"], r["replaces"]) for r in rows] != jobs:
            raise ValueError("wrong slot")
        for r in rows:
            info, _, _ = native(out, r["address"])
            if info["sha256"] != r["sha256"] or r["sha256"] in existing:
                raise ValueError("unmatched or repeated input")
            existing.add(r["sha256"])
        result[name] = rows
    validate([r for group in result.values() for r in group])
    return result


def run(o, source, out):
    if os.environ.get("PYTHONHASHSEED") != "0":
        raise ValueError("require fixed worker hash seed")
    install(source.resolve())
    (out / "native").mkdir(parents=True)
    plan = plans(o)
    save(
        out / "plan.json",
        dict(jobs=plan, source=PIN, archive=ARCHIVE, recipe=digest(ROOT / "recipe.json")),
    )
    rows = []
    files = {}
    with mp.get_context("fork").Pool(8) as pool:
        for name, jobs in plan.items():
            path = out / f"{name}.jsonl"
            with path.open("x") as stream:
                for row in pool.imap(generate, [(out, job) for job in jobs]):
                    rows.append(row)
                    print(json.dumps(row, allow_nan=False), file=stream)
            files[path.name] = digest(path)
            print(name, len(jobs), flush=True)
    validate(rows)
    save(out / "receipt.json", dict(files=files, plan=digest(out / "plan.json"), n=len(rows)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "source", "out"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    run(args.root, args.source, args.out)
