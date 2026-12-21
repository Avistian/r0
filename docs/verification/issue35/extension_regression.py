"""Audit the archived #367 regression blocks and restore selected episodes only."""

import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import matched_design as design
import recover
import scale_candidates as cat
import scale_measure as measure
import scale_publish as publish
import scale_stock as stock
from architecture35 import frozen

PINS = Path(__file__).with_name("extension-regression.json")
IDENTITY = "2f7011faead3aca78f550d00d7cd649622eef15de7ad59a18bf762fd3a148267"


def archive(base):
    catalog = stock.read(PINS, IDENTITY)
    batches = {}
    locations = {}
    reasons = Counter()
    for name, (seal, digest) in catalog.items():
        path = base / f"measure221-regression-{name}-1.jsonl"
        plan = base / f"origins221-{name}-1.jsonl"
        batch = cat.addition(name, path, digest, source=seal, proof=plan)
        batches[name] = batch
        header, *origins = map(json.loads, plan.read_bytes().splitlines())
        _, *measurements = map(json.loads, path.read_bytes().splitlines())
        if name != "surplus":
            block = base / ("kept-reg-" + name.rsplit("-", 1)[1])
            receipt = stock.read(block / "receipt.json", header["receipt"])
            if frozen.sha(block / "ledger.jsonl") != receipt["ledger_sha256"]:
                raise ValueError("unapproved raw regression block")
        for raw, record in zip(origins, measurements, strict=True):
            if "base" not in record:
                reasons[record["rejected"]] += 1
                continue
            if raw["source_sha256"] in locations:
                raise ValueError("overlapping regression proposals")
            locations[raw["source_sha256"]] = (name, raw, record)
    return batches, locations, reasons


def regressions(old, base):
    """Use the first complete, qualifying block prefix of each family."""
    batches, locations, refused = archive(base)
    stats, decisions = {}, {}
    for family, ids in cat.FAMILIES.items():
        inventory = cat.leftover(old) + batches["surplus"]
        decisions[family] = []
        for number in ids:
            block = f"{family}-{number}"
            if block in batches:
                inventory.extend(batches[block])
                stats[block] = cat.regression(inventory, old.first)[family]
                decisions[family].append((number, stats[block]["need_more"]))
    cat.verify_prefix(decisions)
    if set(batches) != {"surplus", *stats}:
        raise ValueError("unplanned regression batch")
    proof = dict(archive=IDENTITY, eligible=len(locations), refusals=refused, blocks=stats)
    return batches, locations, proof


def materialize(job):
    item, source, tag, observed, path, out = job
    if any(
        source[k] != tag[k]
        for k in ("identity", "source_sha256", "address", "sha256", "task_type", "active")
    ):
        raise ValueError("wrong regression origin")
    row = dict(source, arm=tag["arm"], block=tag["block"])
    by = dict(original=item.original, kept=item.kept, corruption=item.corruption)
    with TemporaryDirectory() as work:
        if path is None:
            path = Path(work) / "raw.npz"
            path.write_bytes(recover.original(item.arm, row))
        raw = publish.recover((row, path, tag["mask"]), observed, by)
        recover.save(out, item, raw)
    return item.arm


def raw_rows(base, s1, names):
    result = {}
    for name in sorted(names):
        if name == "surplus":
            for arm in ("history", "native"):
                file = s1 / arm / "pool/selection.jsonl"
                ledger = measure.reg.a.checked(file, recover.PROOFS[arm])
                for row in map(json.loads, ledger.splitlines()):
                    if row["slot"] is None and measure.reg.spare(row):
                        result[row["identity"]] = (row, None)
        else:
            folder = base / ("kept-reg-" + name.rsplit("-", 1)[1])
            for row in map(json.loads, (folder / "ledger.jsonl").read_bytes().splitlines()):
                if row.get("selected") and row["task"] == "regression":
                    path = folder / "payloads" / (row["identity"] + ".npz")
                    result[row["identity"]] = (row, path)
    return result


def restore(base, folder, s1, upstream, selected, locations, workers):
    ready = folder / "ready"
    ready.mkdir(exist_ok=True)
    jobs = []
    lookup = raw_rows(base, s1, {name for name, _, _ in locations.values()})
    for item in selected:
        origin = locations.get(item.obs["source_sha256"])
        if origin is None:
            continue
        _, tag, observed = origin
        row, path = lookup[item.original]
        out = ready / (item.identity + ".npz")
        if out.exists():
            if frozen.sha(out) != item.obs["sha256"]:
                raise ValueError("different restored regression")
        else:
            jobs.append((item, row, tag, observed, path, out))
    if not jobs:
        return
    print(f"regression_replay={len(jobs)}", flush=True)
    with ProcessPoolExecutor(
        max_workers=workers, initializer=recover.p.upstream.install, initargs=(upstream.resolve(),)
    ) as executor:
        for i, _ in enumerate(executor.map(materialize, jobs), 1):
            if i % 50 == 0 or i == len(jobs):
                print(f"stage=regression checked={i}/{len(jobs)}", flush=True)


def candidates(old, batches):
    """Materialization can run before binary selection because strata are disjoint."""
    groups = design.split_sources(cat.append(old, batches.values()))
    plan = []
    for name in cat.FAMILIES:
        pool = [s.choose(cat.POLICY[-1]) for s in groups[name, 0]]
        plan += design.take(pool, cat.QUOTAS[name, 0], *cat.POLICY[2:4])
    return plan
