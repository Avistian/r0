"""Publish an offline Stage 1 schedule from explicitly pinned 4,096-row inventories."""

import argparse
import hashlib
import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from r0.modules import delivery

DRAW_COUNTS = {
    "native": 1200,
    "equal-weight": 1152,
    "history": 2400,
    "revised-split": 1200,
    "nine-wide": 1200,
}
CONTROL_BLOCKS = {"native": 14, "equal-weight": 20}
RESERVES = {
    "history": ((32, 10, 8, 16), (16, 5, 4, 8)),
    "nine-wide": ((6, 2, 2, 4), (3, 1, 1, 2)),
    "revised-split": ((6, 2, 1, 3), (3, 1, 2, 3)),
}
TASKS = ("classification", "regression")
TABLES, WINDOW = 10_000, 32


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def require_inventories(arm, count):
    required = CONTROL_BLOCKS.get(arm, 10)
    if count != required:
        raise ValueError(f"{required} complete {arm} inventories required")


def check_blocks(rows, arm):
    if len({r["identity"] for r in rows}) != len(rows):
        raise ValueError("duplicate task in selected inventory")
    if arm not in RESERVES:
        require_inventories(arm, len({r["block"] for r in rows}))
        if any(r["shape"] != "ordinary" for r in rows):
            raise ValueError("reserved control proposal")
        return
    by_block = defaultdict(Counter)
    for r in rows:
        by_block[r["block"]][r["task"], r["shape"]] += 1
    if len(by_block) != 10:
        raise ValueError("ten complete ranked inventories required")
    quotas = (672, 336) if arm == "history" else (654, 354)
    expected = {}
    for task, total, counts in zip(TASKS, quotas, RESERVES[arm], strict=True):
        expected[task, "ordinary"] = total - sum(counts)
        for name, n in zip(("wide", "narrow", "masked", "tail"), counts, strict=True):
            expected[task, name] = n
    if any(counts != expected for counts in by_block.values()):
        raise ValueError("changed task quotas or reservations")


def choose(rows, arm, seed):
    """Return original row indices. Drop only ordinary surplus before local grouping."""
    candidates = [i for i, r in enumerate(rows) if r["selected"]]
    total = len(candidates)
    if total < TABLES:
        raise ValueError("insufficient accepted inventory")
    check_blocks([rows[i] for i in candidates], arm)
    clf = sum(rows[i]["task"] == "classification" for i in candidates)
    # Exact integer nearest-rounding. The two quotas always sum to 10,000.
    target = (TABLES * clf + total // 2) // total
    if not 0 < target < TABLES:
        raise ValueError("insufficient inventory for both task quotas")
    keep = set()
    for task, count in zip(TASKS, (target, TABLES - target), strict=True):
        group = [i for i in candidates if rows[i]["task"] == task]
        reserved = [i for i in group if rows[i]["shape"] != "ordinary"]
        ordinary = [i for i in group if rows[i]["shape"] == "ordinary"]
        if not len(reserved) <= count <= len(group):
            raise ValueError("insufficient ordinary inventory for task quota")
        ordinary.sort(key=lambda i: digest([seed, arm, rows[i]["block"], rows[i]["address"]]))
        keep.update(reserved)
        keep.update(ordinary[: count - len(reserved)])
    selected = [i for i in candidates if i in keep]
    output = []
    for start in range(0, TABLES, WINDOW):
        output.extend(
            sorted(
                selected[start : start + WINDOW],
                key=lambda i: (rows[i]["active"], rows[i]["task_type"], rows[i]["classes"]),
            )
        )
    return output


def checked(path, sha):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"missing or linked file: {path.name}")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError(f"digest mismatch: {path.name}")
    return raw


def hash_id(value):
    return type(value) is str and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def verify_episode(path, row):
    if len(checked(path, row["sha256"])) != row["size"]:
        raise ValueError("payload size mismatch")
    episode = delivery.read_compact_episode(path)
    if not (
        episode.episode_id == episode.source_task_id == row["identity"]
        and episode.context_count == 3072
        and len(episode.query_ids) == 1024
        and len(episode.features) == row["active"]
        and 1 <= row["active"] <= 512
        and episode.task_type == row["task_type"]
        and len(episode.classes) == row["classes"]
    ):
        raise ValueError("episode metadata mismatch")


def publish_ready(ready, rows, payloads, recipe, plan, ledger, *, cap):
    """Build the immutable prepared-source directory without copying payload bytes."""
    if ready.exists() or ready.is_symlink():
        raise FileExistsError(ready)
    if not rows or len(set(r["identity"] for r in rows)) != len(rows):
        raise ValueError("empty or duplicate schedule")
    tasks = []
    for r in rows:
        if not hash_id(r["identity"]) or type(r["size"]) is not int or r["size"] <= 0:
            raise ValueError("invalid prepared task")
        tasks.append(
            dict(identity=r["identity"], stratum=r["family"], size=r["size"], sha256=r["sha256"])
        )
    body = dict(recipe=recipe, tasks=tasks)
    identity = digest(body)
    raw = (
        json.dumps(dict(**body, identity=identity, plan=plan, ledger=ledger), sort_keys=True) + "\n"
    ).encode()
    occupied = len(raw) + sum(t["size"] for t in tasks)
    if type(cap) is not int or occupied > cap:
        raise ValueError("prepared schedule exceeds storage allowance")
    with TemporaryDirectory(dir=ready.parent) as temp:
        stage = Path(temp) / "ready"
        stage.mkdir()
        for row in rows:
            name = row["identity"] + ".npz"
            source = payloads[row["block"]] / name
            if source.is_symlink() or not source.is_file() or source.stat().st_size != row["size"]:
                raise ValueError("payload size or type mismatch")
            path = stage / name
            path.hardlink_to(source)
            verify_episode(path, row)
        (stage / "schedule.json").write_bytes(raw)
        stage.rename(ready)
    return dict(identity=identity, schedule=hashlib.sha256(raw).hexdigest(), occupied=occupied)


def load_blocks(plan, pin, out):
    config = json.loads(checked(plan, pin))
    arm, recipe, blocks = config["arm"], config["recipe"], config["blocks"]
    if (
        type(config["seed"]) is not int
        or arm not in DRAW_COUNTS
        or not hash_id(recipe)
        or config["seed"] not in (36701, 36702)
    ):
        raise ValueError("invalid arm, recipe or training seed")
    if not blocks or type(blocks[0]["block"]) is not int or blocks[0]["block"] < 86:
        raise ValueError("empty or reserved inventory")
    rows, receipts, payloads = [], [], {}
    for block, entry in enumerate(blocks, blocks[0]["block"]):
        root = plan.parent / entry["path"]
        if root.is_symlink() or out.resolve().is_relative_to(root.resolve()):
            raise ValueError("output must be outside source inventories")
        meta = json.loads(checked(root / "receipt.json", entry["sha256"]))
        if (
            entry["block"] != block
            or meta["block"] != block
            or meta["arm"] != arm
            or (meta["rows"], meta["context"]) != (4096, 3072)
            or not hash_id(meta["source"])
            or (arm in RESERVES and not hash_id(meta["library_sha256"]))
            or (arm not in RESERVES and meta["library_sha256"] is not None)
            or (receipts and any(meta[k] != receipts[0][k] for k in ("source", "library_sha256")))
            or meta["recipe"] != recipe
            or meta["status"] not in ("READY", "HOLD")
        ):
            raise ValueError("changed block shape, source, arm, recipe or status")
        ledger = checked(root / "ledger.jsonl", meta["ledger_sha256"])
        data = [json.loads(line) for line in ledger.splitlines()]
        chosen = [r for r in data if r["selected"]]
        if (
            meta["proposals"] != len(data)
            or len(data) != DRAW_COUNTS[arm]
            or meta["attempts"] != sum(r["attempted"] for r in data)
            or meta["accepted"] != sum(r["accepted"] for r in data)
            or meta["refused"] != sum(bool(r["failure"]) for r in data)
            or meta["selected"] != len(chosen)
            or meta["payload_bytes"] != sum(r["size"] for r in chosen)
            or not math.isfinite(meta["seconds"])
            or meta["seconds"] < 0
        ):
            raise ValueError("inconsistent receipt accounting")
        if meta["status"] == "READY":
            for r in data:
                if (
                    r["attempted"] is not True
                    or type(r["accepted"]) is not bool
                    or type(r["selected"]) is not bool
                    or bool(r["failure"]) == r["accepted"]
                    or (r["selected"] and not r["accepted"])
                    or (arm not in RESERVES and r["selected"] != r["accepted"])
                    or r["task"] != ("classification" if r["address"] % 3 else "regression")
                    or not math.isfinite(r["seconds"])
                    or r["seconds"] < 0
                ):
                    raise ValueError("inconsistent proposal decision")
            for r in chosen:
                if (
                    not all(hash_id(r[k]) for k in ("identity", "sha256", "source_sha256"))
                    or not r["family"]
                    or (r["task"] == "regression") != (r["task_type"] == "regression")
                ):
                    raise ValueError("invalid selected proposal")
            folder = root / "payloads"
            if folder.is_symlink() or {p.name for p in folder.iterdir()} != {
                r["identity"] + ".npz" for r in chosen
            }:
                raise ValueError("payload inventory mismatch")
            payloads[block] = folder
        rows.extend(dict(r, block=block) for r in data)
        receipts.append(dict(meta, sha256=entry["sha256"]))
    for key in ("address", "identity", "source_sha256", "sha256"):
        seen = {}
        for r in rows:
            value = r[key]
            if value is None:
                continue
            # Distinct failed draws can collapse to identical constant arrays.
            # Neither draw can supply a payload. Both still count against cost.
            refused_only = (
                key == "source_sha256"
                and r["failure"] == "quality"
                and r["accepted"] is False
                and r["selected"] is False
                and r["sha256"] is None
                and r["size"] == 0
            )
            if value in seen and not (seen[value] and refused_only):
                raise ValueError(f"duplicate {key}")
            seen[value] = refused_only
    return config, rows, receipts, payloads


def exposure(rows):
    return {
        key: dict(Counter(r[key] for r in rows))
        for key in ("task", "task_type", "family", "shape", "active", "classes")
    }


def assemble(plan, pin, out, cap):
    start = time.monotonic()
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    config, rows, blocks, payloads = load_blocks(plan, pin, out)
    arm, seed = config["arm"], config["seed"]
    reason = None
    try:
        require_inventories(arm, len(blocks))
        if any(b["status"] != "READY" for b in blocks):
            raise ValueError("incomplete source block")
        order = choose(rows, arm, seed)
    except ValueError as exc:
        reason = str(exc)
        order = []
    slots = {i: j for j, i in enumerate(order)}
    retained = {i: j for j, i in enumerate(sorted(order))}
    selected = [rows[i] for i in order]
    counts = Counter()
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp) / "bundle"
        stage.mkdir()
        ledger = stage / "selection.jsonl"
        with ledger.open("x") as stream:
            for i, r in enumerate(rows):
                if not r["attempted"]:
                    decision = "not_attempted"
                elif not r["accepted"]:
                    decision = "refused"
                elif not r["selected"]:
                    decision = "unselected"
                elif reason:
                    decision = "held"
                else:
                    decision = "scheduled" if i in slots else "surplus"
                counts[decision] += 1
                print(
                    json.dumps(
                        dict(
                            r, slot=slots.get(i), before_grouping=retained.get(i), decision=decision
                        ),
                        sort_keys=True,
                        allow_nan=False,
                    ),
                    file=stream,
                )
        ledger_sha = hashlib.sha256(ledger.read_bytes()).hexdigest()
        # Verify retained surplus too. It is not linked into ready or available for fallback.
        if not reason:
            for i, r in enumerate(rows):
                if r["selected"] and i not in slots:
                    verify_episode(payloads[r["block"]] / (r["identity"] + ".npz"), r)
        ready = (
            {}
            if reason
            else publish_ready(
                stage / "ready",
                selected,
                payloads,
                config["recipe"],
                pin,
                ledger_sha,
                cap=cap - ledger.stat().st_size,
            )
        )
        result = dict(
            version="pilot-367-schedule-v1",
            status="HOLD" if reason else "READY",
            reason=reason,
            arm=arm,
            seed=seed,
            recipe=config["recipe"],
            plan=pin,
            blocks=blocks,
            window=WINDOW,
            cap=cap,
            ledger=ledger_sha,
            decisions=dict(counts),
            attempts=sum(b["attempts"] for b in blocks),
            refused=sum(b["refused"] for b in blocks),
            prep_seconds=math.fsum(b["seconds"] for b in blocks),
            payload_bytes=sum(b["payload_bytes"] for b in blocks),
            assembly_seconds=time.monotonic() - start,
            tasks=len(order),
            examples=len(order) * 1024,
            exposure=exposure(selected),
            **ready,
        )
        (stage / "published.json").write_text(
            json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n"
        )
        if (
            sum(p.stat().st_size for p in stage.iterdir() if p.is_file()) + ready.get("occupied", 0)
            > cap
        ):
            raise ValueError("publication exceeds storage allowance")
        stage.rename(out)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--storage-bytes", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = assemble(args.plan, args.plan_sha256, args.out, args.storage_bytes)
    print(result["status"], result["tasks"], result["reason"] or result["schedule"])
    return 0 if result["status"] == "READY" else 1


if __name__ == "__main__":
    raise SystemExit(main())
