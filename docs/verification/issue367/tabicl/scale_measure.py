"""Measure additional training candidates from labeled rows, without training or evaluation."""

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import context_draw as draw
import coverage_receipt as receipt
import matched_bank as bank
import matched_freeze as freeze
import matched_table as mt
import matched_trim as trim
import scale_binary as gen
import scale_regression as reg
import torch
import typed_graph
from mixture367 import context_screen, training_windows
from official_reference import no_network


def unique(items):
    for k in ("identity", "sha256", "source_sha256"):
        keys = {row[k] for row in items}
        if len(keys) != len(items) or not all(reg.a.hash_id(key) for key in keys):
            raise ValueError(f"duplicate or invalid {k}")


def intake(folder, seal):
    raw = reg.a.checked(folder / "selection.jsonl", seal)
    if not raw.endswith(b"\n"):
        raise ValueError("partial generation ledger")
    lines = iter(raw.splitlines())
    info = json.loads(next(lines))
    part, total = info["part"], info["parts"]
    if not 0 <= part < total <= 64:
        raise ValueError("unrecognized partition")
    positions = (gen.pilot() if info["pilot"] else gen.requests())[part::total]
    programs = (gen, gen.policy, typed_graph, gen.draw, reg.p.upstream, receipt, mt)
    expected = {p.name: mt.sha(p.read_bytes()) for p in (Path(m.__file__) for m in programs)}
    if (
        info["address"] != positions
        or info["code"] != expected
        or info["archive"] != reg.p.upstream.ARCHIVE
    ):
        raise ValueError("different request schedule or generation code")
    rows = []
    for i in positions:
        for j in range(128):
            line = next(lines, None)
            if line is None:
                raise ValueError("incomplete generation ledger")
            record = json.loads(line)
            req = gen.policy.request(i, j)
            if record["request"] != json.loads(freeze.compact(asdict(req))):
                raise ValueError("unplanned generation address")
            if record["reason"] == "accepted":
                rows.append(record)
                break
            if "sha256" in record or not record["reason"]:
                raise ValueError("unexpected refused payload")
    if next(lines, None) is not None:
        raise ValueError("extra generation attempts")
    unique(rows)
    if {r["identity"] + ".npz" for r in rows} != {p.name for p in (folder / "ready").iterdir()}:
        raise ValueError("unmatched payloads")
    return info, rows


def binary(folder, row):
    req = row["request"]
    if row["task_type"] != "binary" or req["task"] != "binary" or req["classes"] != 2:
        raise ValueError("wrong binary request")
    path = folder / "ready" / (row["identity"] + ".npz")
    raw = reg.a.checked(path, row["sha256"])
    if len(raw) != row["size"] or mt.reason(mt.decode(raw)):
        raise ValueError("unexpected binary support")
    if dict(receipt.inspect(folder, row)) != row["checks"]:
        raise ValueError("window coverage changed")
    base = draw.base_observation(folder, row)
    n = base["minority"]
    if (
        bank.exclusion(base)
        or base["classes"] != 2
        or base["features"]["width"] != row["active"]
        or n != row["minority"]
        or (n <= 612) != req["rare"]
        or n < 32
    ):
        raise ValueError("binary profile changed")
    return dict(arm="rare" if req["rare"] else "supplement", base=base, address=req["slot"])


def candidates(pool, block, proof, digest, out, library):
    info, *tags = map(json.loads, reg.a.checked(proof, digest).splitlines())
    name = info["arm"]
    if info["pins"] != reg.EXPECTED or info["pilot"] is not None or info["hash_seed"] != 0:
        raise ValueError("need a complete origin audit")
    if info["programs"] != reg.code():
        raise ValueError("different source programs")
    spare, excluded, addresses = reg.surplus(pool, out)
    if name == "surplus":
        if block is not None or info["receipt"] is not None:
            raise ValueError("unexpected inventory")
        rows = spare
    else:
        if name not in reg.NEW or block is None:
            raise ValueError("new block required")
        excluded.update(r["source_sha256"] for r, _ in spare)
        rows = reg.recent(block, name, info["receipt"], excluded, addresses, library)
    if len(rows) != info["rows"]:
        raise ValueError("wrong replay count")
    unique([r for r, _ in rows])
    joined = []
    for (row, path), tag in zip(rows, tags, strict=True):
        if (
            any(
                tag[k] != row[k]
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
            )
            or len(tag["mask"]) != row["active"]
            or set(tag["mask"]) - {"C", "N"}
        ):
            raise ValueError("unmatched reconstruction record")
        joined.append((row, path, tag["mask"]))
    return joined


def regression_bytes(row, path, mask):
    raw = reg.a.checked(path, row["sha256"])
    episode = mt.decode(raw)
    v = episode.view
    if row["task_type"] != "regression" or v.task_type != "regression" or len(raw) != row["size"]:
        raise ValueError("wrong regression candidate")
    args = (v.values[:3072], v.tags[:3072], v.strings, v.context_targets)
    reason = context_screen.screen(*args, 768, False, aliases=True)
    reason = reason or training_windows.inspect(*args, v.classes, context_screen.screen)
    if reason:
        return None, reason, []
    data = mt.transform(raw, row, mask)
    reason = mt.reason(mt.decode(data))
    kept = []
    if reason == "constant":
        data, kept = trim.drop(data)
        reason = mt.reason(mt.decode(data)) if data is not None else "width"
    return data, reason, kept


def regression(job, home):
    row, path, mask = job
    data, reason, kept = regression_bytes(row, path, mask)
    record = dict(arm=row["arm"], address=row["address"], source=row["source_sha256"], kept=kept)
    if reason:
        return dict(record, rejected=reason)
    table = mt.decode(data)
    item = dict(
        identity=table.episode_id,
        sha256=mt.sha(data),
        task_type="regression",
        source_sha256=row["source_sha256"],
        active=len(table.view.features),
    )
    with TemporaryDirectory(dir=home) as tmp:
        folder = Path(tmp)
        (folder / "ready").mkdir()
        bank.publish(folder, data, item["identity"])
        base = draw.base_observation(folder, item)
        reason = bank.exclusion(base)
        if reason:
            return dict(record, rejected=reason)
        if (
            base["classes"] != 0
            or base["effective"] != "regression"
            or base["features"]["width"] != item["active"]
        ):
            raise ValueError("task changed")
        record["base"] = base
        policy = bank.variant(base["selection_sha256"], bank.MAX_MASK)
        if policy and row["arm"] in bank.AUGMENT and not base["support_missing"]:
            record["variant"] = draw.changed(folder, folder, item, base, policy)
    return record


def code():
    modules = (
        draw,
        mt,
        bank,
        trim,
        draw.inputs,
        draw.probes,
        draw.probes.binary_signal,
        gen,
        reg,
        receipt,
        gen.policy,
        context_screen,
        training_windows,
        draw.supply,
        freeze,
    )
    paths = [Path(__file__), *(Path(m.__file__) for m in modules)]
    return {p.name: mt.sha(p.read_bytes()) for p in paths}


def run(args):
    torch.set_num_threads(1)
    if args.kind == "binary":
        if args.pool or args.block:
            raise ValueError("unexpected binary inventory path")
        plan, jobs = intake(args.input, args.sha256)
        if bool(plan["pilot"]) != args.pilot:
            raise ValueError("unmatched pilot switch")
        details = dict(kind=args.kind, part=plan["part"], parts=plan["parts"], pilot=args.pilot)
    else:
        if not args.pool or args.pilot:
            raise ValueError("need the regression inventory")
        jobs = candidates(args.pool, args.block, args.input, args.sha256, args.out, args.library)
        details = dict(kind=args.kind, pilot=False)
    header = dict(details, source=args.sha256, code=code(), size=len(jobs))
    started = time.monotonic()
    kept = 0
    with args.out.open("xb") as stream:
        stream.write(freeze.compact(header) + b"\n")
        for pos, job in enumerate(jobs, 1):
            if args.kind == "binary":
                record = binary(args.input, job)
            else:
                record = regression(job, args.out.parent)
            kept += int("base" in record)
            stream.write(freeze.compact(record) + b"\n")
            if pos == 1 or pos % 25 == 0 or pos == len(jobs):
                stream.flush()
                print(
                    "measured",
                    pos,
                    len(jobs),
                    "eligible",
                    kept,
                    round(time.monotonic() - started, 1),
                    flush=True,
                )
    print("verified", mt.sha(args.out.read_bytes()), flush=True)


if __name__ == "__main__":
    sys.addaudithook(no_network)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", required=True, choices=("binary", "regression"))
    parser.add_argument(
        "--input", required=True, type=Path, help="Generated folder or origin proof"
    )
    parser.add_argument("--sha256", required=True, help="Selection log or origin proof SHA-256")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--pool", type=Path)
    parser.add_argument("--block", type=Path)
    parser.add_argument("--library", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args())
