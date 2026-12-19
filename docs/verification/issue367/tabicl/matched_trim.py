"""Recover varying columns from previously excluded synthetic sources without using queries."""

import argparse
import io
import json
import sys
from collections import Counter
from pathlib import Path

import matched_bank as bank
import matched_table as table
import numpy as np
from official_reference import no_network

ARMS = tuple(bank.blend.SOURCES.values())


def active(view):
    x = table.numeric(
        view.values[: table.N],
        view.tags[: table.N],
        view.strings,
        [f.kind == "categorical" for f in view.features],
    )
    return [i for i, col in enumerate(x.T) if np.unique(col[np.isfinite(col)]).size >= 2]


def drop(raw):
    before = table.decode(raw)
    view = before.view
    kept = active(view)
    if view.context_count != table.N or len(kept) == len(view.features):
        raise ValueError("expected constant predictor in the labeled context")
    if len(kept) < 2:
        return None, kept
    with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
        meta = json.loads(archive["metadata"].tobytes())
        values = archive["values"][:, kept]
        tags = archive["tags"][:, kept]
    meta["features"] = [meta["features"][j] for j in kept]
    key = ["drop-constant-367-v1", table.sha(raw), kept]
    meta["episode_id"] = table.sha(json.dumps(key, separators=(",", ":")).encode())
    data = np.frombuffer(json.dumps(meta, allow_nan=False).encode(), dtype=np.uint8)
    f = io.BytesIO()
    np.savez(f, values=values, tags=tags, metadata=data)
    payload = f.getvalue()
    after = table.decode(payload)
    result = after.view
    if (
        after.episode_id == before.episode_id
        or after.source_task_id != before.source_task_id
        or view.row_ids != result.row_ids
        or view.context_targets != result.context_targets
        or before.query_targets != after.query_targets
        or view.task_type != result.task_type
        or view.context_count != result.context_count
        or view.classes != result.classes
        or view.strings != result.strings
        or result.features != tuple(view.features[j] for j in kept)
        or not np.array_equal(result.values, values)
        or not np.array_equal(result.tags, tags)
    ):
        raise ValueError("changed synthetic source or remaining observations")
    return payload, kept


def attempt(entry, original, arm, folder, masks):
    location, row, _ = entry
    source = (location / "ready" / (row["identity"] + ".npz")).read_bytes()
    if (
        table.sha(source) != original["raw"]
        or original["original"] != row["identity"]
        or original["key"] != row["source_sha256"]
    ):
        raise ValueError("unexpected source for constant removal")
    current = source
    if arm in table.RECOVER:
        current = table.transform(source, row, masks[row["identity"]])
    if table.reason(table.decode(current)) != "constant":
        raise ValueError("different original exclusion")
    payload, kept = drop(current)
    fields = {k: original[k] for k in ("original", "key", "raw")}
    record = dict(fields, trim=kept, previous=row["active"])
    if payload is None:
        return dict(record, rejected="width")
    short = dict(row, active=len(kept))
    base = bank.candidate(folder, short, payload, None)
    if "rejected" in base:
        return dict(record, **base)
    record["base"] = base
    corruption = bank.variant(record["key"], bank.MAX_MASK)
    if arm in bank.AUGMENT and corruption and not base["observed"]["support_missing"]:
        changed = table.transform(payload, base, corruption=corruption)
        record["variant"] = bank.candidate(folder, short, changed, None, corruption=corruption)
    return record


def manifest(arm, proof, rows):
    return dict(
        arm=arm,
        input_sha256=table.sha(proof),
        programs={**bank.code(), "matched_trim.py": table.sha(Path(__file__).read_bytes())},
        diagnostic_only=True,
        eligible=sum("base" in r for r in rows),
        typed=sum(bool(r.get("base", {}).get("observed", {}).get("categorical")) for r in rows),
        drops=sum(r["previous"] - len(r["trim"]) for r in rows),
        rejected=Counter(r["rejected"] for r in rows if "rejected" in r),
        records=table.sha(json.dumps(rows, sort_keys=True, allow_nan=False).encode()),
    )


def fresh_input(root, arm):
    location = root / "bank" / arm
    proof = (location / "receipt.json").read_bytes()
    raw = (location / "items.jsonl").read_bytes()
    if table.sha(raw) != json.loads(proof)["records"]:
        raise ValueError("source candidates changed")
    return proof, list(map(json.loads, raw.splitlines()))[1:]


def recover(root, pool, arm):
    folder = root / "trim" / arm
    (folder / "ready").mkdir(parents=True)
    _, entries = bank.catalog(root, pool, arm)
    masks = bank.contrast.origins(root)
    proof, records = fresh_input(root, arm)
    cases = [
        (entry, r)
        for entry, r in zip(entries, records, strict=True)
        if r.get("rejected") == "constant"
    ]
    rows = []
    with (folder / "items.jsonl").open("x") as f:
        for i, (entry, item) in enumerate(cases, 1):
            result = attempt(entry, item, arm, folder, masks)
            rows.append(result)
            print(json.dumps(result, sort_keys=True, allow_nan=False), file=f, flush=True)
            if i % 25 == 0 or i == len(cases):
                print(f"source={arm} checked={i}/{len(cases)}", flush=True)
    receipt = manifest(arm, proof, rows)
    with (folder / "receipt.json").open("x") as f:
        print(json.dumps(receipt, sort_keys=True), file=f)
    print(arm, receipt["eligible"], receipt["typed"], receipt["rejected"])


def merge(root, arm, proof, records):
    folder = root / "trim" / arm
    repaired = list(map(json.loads, (folder / "items.jsonl").read_bytes().splitlines()))
    raw = (folder / "receipt.json").read_bytes()
    info = manifest(arm, proof, repaired)
    if json.loads(raw) != info:
        raise ValueError("different constant removal policy or result")
    ids = [i for i, r in enumerate(records) if r.get("rejected") == "constant"]
    for i, updated in zip(ids, repaired, strict=True):
        if any(updated[k] != records[i][k] for k in ("key", "raw", "original")):
            raise ValueError("different recovered source")
        records[i] = updated
    return dict(sha256=table.sha(raw), positions=len(ids), eligible=info["eligible"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--pool", type=Path, required=True)
    ap.add_argument("--arm", choices=ARMS, required=True)
    args = ap.parse_args()
    sys.addaudithook(no_network)
    recover(args.root, args.pool, args.arm)
