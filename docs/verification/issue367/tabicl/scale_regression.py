"""Identify unused training regressions and replay every selected feature origin offline."""

import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import graph_rewrites
import numpy as np
import replay_origins as provenance
import torch
from mixture367 import assemble as a
from mixture367 import pilot_recipe as p
from official_reference import no_network

PINS = (
    Path(a.__file__).resolve().parents[2] / "docs/verification/issue367/assembly/supply/pins.json"
)
EXPECTED = "54bbbc9aeaceb836165a9a9f12a4aca5ff4f10a22b62c3c7a25210d016a3bace"
NEW = {"history": (110, 112, 114, 116), "nine-wide": (111, 113, 115), "native": (117, 118)}
ELIGIBLE = range(86, 94)


def spare(r):
    return r["decision"] == "surplus" and r["task"] == "regression" and r["block"] in ELIGIBLE


def surplus(root, out):
    """Use only the five signed schedules and their source ledgers, with no replacement."""
    pins = json.loads(a.checked(PINS, EXPECTED))
    candidates = []
    excluded = set()
    addresses = set()
    for arm, pin in pins.items():
        folder = root / arm / "pool"
        doc = json.loads(a.checked(folder / "published.json", pin))
        if doc["status"] != "READY" or doc["arm"] != arm or doc["recipe"] != p.recipe(arm):
            raise ValueError("unapproved inventory")
        config, rows, blocks, payloads = a.load_blocks(
            folder.parent / "plan.json", doc["plan"], out
        )
        if (
            config["arm"] != arm
            or config["recipe"] != doc["recipe"]
            or any(b["status"] != "READY" for b in blocks)
        ):
            raise ValueError("different source blocks")
        slots = {i: j for j, i in enumerate(a.choose(rows, arm, config["seed"]))}
        ledger = a.checked(folder / "selection.jsonl", doc["ledger"])
        for i, (r, actual) in enumerate(
            zip(rows, map(json.loads, ledger.splitlines()), strict=True)
        ):
            if actual["slot"] != slots.get(i) or any(actual[k] != v for k, v in r.items()):
                raise ValueError("different frozen proposal")
            addresses.add(r["address"])
            if i in slots or r["block"] not in ELIGIBLE:
                if r.get("source_sha256"):
                    excluded.add(r["source_sha256"])
                continue
            if spare(actual) and arm in ("history", "native", "nine-wide"):
                if not r["accepted"] or not r["selected"] or r["task_type"] != "regression":
                    raise ValueError("unselected inventory member")
                path = payloads[r["block"]] / (r["identity"] + ".npz")
                candidates.append((dict(r, arm=arm), path))
    items = [(r, payload) for r, payload in candidates if r["source_sha256"] not in excluded]
    if Counter(r["arm"] for r, _ in items) != {"native": 761, "history": 10} or len(
        {r["source_sha256"] for r, _ in items}
    ) != len(items):
        raise ValueError("changed surplus or ambiguous provenance")
    return items, excluded, addresses


def routed(rows, arm, block):
    """Derive the requested responses again from the frozen plan and routing signals."""
    plan = p.plan(arm, block)
    for proposal, row in zip(plan, rows, strict=True):
        if any(proposal[k] != row[k] for k in ("address", "width", "shape", "task")):
            raise ValueError("wrong address or generator request")
        # Only the wide classification rule reads active width. Wide features are unchanged.
        proposal["active"] = row["active"]
        if arm in p.SPLIT and proposal["shape"] == "ordinary":
            proposal["signal"] = row["signal"]
    p.route(arm, block, plan)
    for proposal, row in zip(plan, rows, strict=True):
        if any(proposal.get(k) != row.get(k) for k in ("family", "setting", "requested_classes")):
            raise ValueError("unapproved response parameters")
        if "operation" in proposal and proposal["operation"] != row["operation"]:
            raise ValueError("unapproved response operation")
        # History and Native derive their final operation during render.


def ranked(rows, arm, library):
    """Repeat the frozen source ranking before accepting any new selected flags."""
    if arm == "native":
        if p.select(arm, rows, None) != {r["address"] for r in rows if r["selected"]}:
            raise ValueError("changed native source selection")
        return
    if library is None:
        raise ValueError("the frozen split library is required")
    panels = p.reference(arm, library, [r["source_sha256"] for r in rows])
    selection = p.select(arm, [dict(r, selected=False) for r in rows], panels)
    if selection != {r["address"] for r in rows if r["selected"]}:
        raise ValueError("the ranked source selection changed")
    limits = (672, 336) if arm == "history" else (654, 354)
    expected = {}
    for task, n, counts in zip(a.TASKS, limits, a.RESERVES[arm], strict=True):
        expected[task, "ordinary"] = n - sum(counts)
        for k, v in zip(("wide", "narrow", "masked", "tail"), counts, strict=True):
            expected[task, k] = v
    if Counter((r["task"], r["shape"]) for r in rows if r["selected"]) != expected:
        raise ValueError("different source shape quotas")


def positions(row, x, table, categories):
    """Determine feature origins from the generator's choices before looking at queries."""
    if row["operation"] == "narrow":
        indices = graph_rewrites.narrow(row, x[:3072], table[:3072])
    elif row["operation"] in (
        "masked",
        "quantized",
        "tail",
        "noisy",
        "unmasked",
        "curved",
        "native",
    ):
        # The older History draw can permute all columns without reducing width.
        # Fail closed when this cannot be distinguished from bins or masking.
        if (
            row["arm"] == "history"
            and row["shape"] == "ordinary"
            and row["operation"] in ("quantized", "masked")
            and x.shape[1] <= 4
        ):
            raise ValueError("unresolved History permutation")
        if x.shape != table.shape or x.shape[1] != len(categories):
            raise ValueError("unexpected column layout")
        indices = range(x.shape[1])
    else:
        raise ValueError("unrecognized transformation")
    return "".join("C" if categories[i] else "N" for i in indices)


def reconstruct(row, path, folder, origin):
    """Recover the generating columns, then require byte-for-byte response replay."""
    from r0.modules import delivery

    a.verify_episode(path, row)
    i, w = row["address"], row["width"]
    with TemporaryDirectory(dir=folder) as tmp:
        base = Path(tmp)
        p.upstream.produce((base, i, 4096, 3072), widths=(w,) * 4)
        with np.load(base / f"{i}.npz", allow_pickle=False) as t:
            x, y = t["x"], t["y"]
        if provenance.sha(x.tobytes() + y.tobytes()) != row["source_sha256"]:
            raise ValueError("different graph source")
        if (
            row["arm"] in p.SPLIT
            and row["shape"] == "ordinary"
            and p.signal(row, x, y) != row["signal"]
        ):
            raise ValueError("different routing signal")
        categories = origin.take(x)
        again = dict(row)
        table = p.render(row["arm"], again, x, y)
        if not table.accepted or again["operation"] != row["operation"]:
            raise ValueError("different response operation or filter decision")
        mask = positions(row, x, table.x, categories)
        if table.identity != row["identity"] or len(mask) != row["active"]:
            raise ValueError("changed delivered episode")
        # A mismatch is an integrity failure. Never select or reject by matching query values.
        copy = base / "replayed.npz"
        # Original S1 payloads predate the optional lossless FP32 transport.
        with np.load(path, allow_pickle=False) as t:
            version = json.loads(t["metadata"].tobytes())["version"]
        delivery.write_episode(copy, table.episode(), available_bytes=128 << 20, version=version)
        if copy.read_bytes() != a.checked(path, row["sha256"]):
            raise ValueError("delivered inputs or regression response did not reproduce")
    return mask


def code():
    modules = (a, p, p.upstream, provenance, graph_rewrites)
    paths = [Path(__file__), *(Path(m.__file__) for m in modules)]
    return {path.name: provenance.sha(path.read_bytes()) for path in paths}


def recent(folder, arm, seal, excluded, addresses, library):
    """Read one separately generated block, use only its selected regressions."""
    info = json.loads(a.checked(folder / "receipt.json", seal))
    block = info["block"]
    if type(block) is not int or block not in NEW[arm]:
        raise ValueError("unrecognized new block")
    plan = p.plan(arm, block)
    checks = dict(
        arm=arm,
        block=block,
        recipe=p.recipe(arm),
        status="READY",
        rows=4096,
        context=3072,
        source=p.upstream.ARCHIVE,
        library_sha256=None if arm == "native" else p.LIBRARY_SHA256,
        attempts=len(plan),
        proposals=len(plan),
        selected=info["accepted"] if arm == "native" else 1008,
    )
    if any(v != info[k] for k, v in checks.items()) or "version" in info:
        raise ValueError("unmatched replenishment inventory")
    ledger = a.checked(folder / "ledger.jsonl", info["ledger_sha256"])
    records = list(map(json.loads, ledger.splitlines()))
    if (
        len(records) != len(plan)
        or info["accepted"] != sum(r["accepted"] for r in records)
        or info["refused"] != sum(bool(r["failure"]) for r in records)
    ):
        raise ValueError("different task receipt")
    routed(records, arm, block)
    ranked(records, arm, library)
    choices = []
    occupied = set()
    marked = 0
    for row in records:
        key = row["source_sha256"]
        if (
            row["address"] in addresses
            or not a.hash_id(key)
            or key in excluded
            or key in occupied
            or not row["attempted"]
            or (row["selected"] and not row["accepted"])
        ):
            raise ValueError("overlap or invalid source")
        addresses.add(row["address"])
        occupied.add(key)
        if row["selected"]:
            marked += 1
            if row["task"] == "regression":
                if row["task_type"] != "regression" or not a.hash_id(row["identity"]):
                    raise ValueError("wrong regression metadata")
                choices.append(
                    (
                        dict(row, arm=arm, block=block),
                        folder / "payloads" / (row["identity"] + ".npz"),
                    )
                )
    expected = {
        "history": 336,
        "nine-wide": 354,
        "native": sum(r["task"] == "regression" and r["accepted"] for r in records),
    }
    if not choices or len(choices) != expected[arm] or marked != info["selected"]:
        raise ValueError("incomplete new block")
    return choices


def audit(rows, upstream, out, header):
    p.upstream.install(upstream.resolve())
    from tabicl.prior._graph_scm import GraphSCM

    if list(set(["x", "y"])) != ["y", "x"]:
        raise RuntimeError("unexpected graph iteration order")
    origin = provenance.Origin(GraphSCM)
    sys.stdout.flush()
    began = time.monotonic()
    with TemporaryDirectory(dir=out.parent) as tmp, out.open("x") as f:
        base = Path(tmp)
        print(json.dumps(header, sort_keys=True), file=f, flush=True)
        for n, (row, path) in enumerate(rows, 1):
            mask = reconstruct(row, path, base, origin)
            record = {
                k: row[k]
                for k in (
                    "arm",
                    "block",
                    "address",
                    "source_sha256",
                    "identity",
                    "sha256",
                    "task_type",
                    "active",
                )
            }
            print(json.dumps(dict(record, mask=mask), sort_keys=True), file=f, flush=True)
            if n == 1 or not n % 20 or n == len(rows):
                print("replayed", n, len(rows), round(time.monotonic() - began, 1), flush=True)


def main(args):
    if sys.flags.ignore_environment or os.environ.get("PYTHONHASHSEED") != "0":
        raise RuntimeError("must set PYTHONHASHSEED=0")
    torch.set_num_threads(1)
    spare_rows, excluded, addresses = surplus(args.pool, args.out)
    blocked = excluded | {r["source_sha256"] for r, _ in spare_rows}
    if args.arm == "surplus":
        if args.block or args.receipt:
            raise ValueError("unexpected new block")
        rows = spare_rows
    else:
        if not args.block or not args.receipt:
            raise ValueError("missing inventory and seal")
        rows = recent(args.block, args.arm, args.receipt, blocked, addresses, args.library)
    if args.limit is not None:
        if not 1 <= args.limit < len(rows):
            raise ValueError("invalid pilot limit")
        rows = rows[: args.limit]
    header = dict(
        arm=args.arm,
        pins=EXPECTED,
        receipt=args.receipt,
        pilot=args.limit,
        rows=len(rows),
        hash_seed=0,
        torch=torch.__version__,
        numpy=np.__version__,
        python=sys.version.split()[0],
        programs=code(),
    )
    audit(rows, args.upstream, args.out, header)
    print("verified", provenance.sha(args.out.read_bytes()), flush=True)


if __name__ == "__main__":
    sys.addaudithook(no_network)
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("pool", "out", "upstream"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--arm", choices=("surplus", *NEW), required=True)
    parser.add_argument("--block", type=Path, help="Directory with the new block")
    parser.add_argument("--library", type=Path)
    parser.add_argument("--receipt")
    parser.add_argument("--limit", type=int)
    main(parser.parse_args())
