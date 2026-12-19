"""Count feature aliases of targets and duplicate contexts without inspecting query labels."""

import argparse
import hashlib
import io
import json
from collections import Counter
from pathlib import Path

import numpy as np
from mixture367 import mixture_schedule as schedules


def flags(x, y, categorical, classification):
    """Use all 3,072 labeled rows. A perfect relation need not be a generator defect."""
    if len(x) != len(y) or len(categorical) != x.shape[1] or not np.isfinite(y).all():
        raise ValueError("unexpected context shape or target")
    complete = np.isfinite(x).all(0)
    direct = np.any((x == y[:, None]).all(0) & complete & ~categorical)
    result = {"direct_numeric": int(direct)}
    if classification:
        labels, first, ids, counts = np.unique(
            y, return_index=True, return_inverse=True, return_counts=True
        )
        if len(labels) < 2:
            raise ValueError("constant class context")
        result["minority_below_5_percent"] = int(min(counts) < 0.05 * len(y))
        # Equal labels must imply equal observed values, and conversely.
        representatives = x[first]
        distinct = (np.diff(np.sort(representatives, axis=0), axis=0) > 0).all(0)
        aliases = distinct & complete & (x == representatives[ids]).all(0)
        result["bijective_numeric"] = int(np.any(aliases & ~categorical))
        result["bijective_nominal"] = int(np.any(aliases & categorical))
        result["recode_only"] = int(aliases.any() and not direct)
    else:
        cols = x[:, complete & ~categorical]
        lo, hi = int(y.argmin()), int(y.argmax())
        if y[lo] == y[hi]:
            raise ValueError("constant regression context")
        delta = cols[hi] - cols[lo]
        candidates = np.flatnonzero(delta != 0)
        unit_y = (y - y[lo]) / (y[hi] - y[lo])
        # Screen cheaply, then require a fit at every labeled row. Include negative slopes.
        for idx in (np.arange(0, len(y), 31), np.arange(len(y))):
            if not len(candidates):
                break
            scaled = (cols[np.ix_(idx, candidates)] - cols[lo, candidates]) / delta[candidates]
            candidates = candidates[(np.abs(scaled - unit_y[idx, None]) <= 1e-6).all(0)]
        result["near_affine"] = int(bool(len(candidates)))
        result["affine_only"] = int(len(candidates) > 0 and not direct)
    return result


def read_context(root, record):
    path = root / record["arm"] / "pool/ready" / (record["identity"] + ".npz")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != record["sha256"]:
        raise ValueError("changed synthetic file")
    with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
        meta = json.loads(archive["metadata"].tobytes())
        n = meta["context_count"]
        if (n, meta["episode_id"]) != (3072, record["identity"]):
            raise ValueError("unexpected context")
        x = archive["values"][:n].astype("<f8")
        tags = archive["tags"][:n]
    # The pinned #367 files store decimal tokens. Recover their values from the dictionary.
    nominal = np.array([f["kind"] == "categorical" for f in meta["features"]])
    if nominal.any():
        strings = np.asarray(meta["strings"], dtype=np.float64)
        x[tags == 3] = strings[x[tags == 3].astype(int)]
    x[tags == 0] = np.nan
    y = np.asarray(meta["context_targets"], dtype="<f8")
    sha = hashlib.sha256()
    sha.update(record["task_type"].encode())
    for data in (nominal, x, y):
        sha.update(np.ascontiguousarray(data))
    return sha.hexdigest(), flags(x, y, nominal, bool(meta["classes"]))


def scan(root):
    pools, pins = schedules.read_pools(root)
    counts, train, held, suspects = {}, {}, set(), {}
    duplicates = Counter()
    for arm, records in schedules.eligible(pools, "shared", range(86, 94)).items():
        totals = Counter()
        for i, record in enumerate(records, 1):
            ident, checks = read_context(root, record)
            totals.update(checks)
            totals["tables"] += 1
            if checks.get("recode_only") or checks.get("affine_only") or checks["direct_numeric"]:
                suspects[record["identity"]] = checks
            original = train.setdefault(ident, record)
            if original is not record:
                duplicates[
                    "shared_source"
                    if original["source_sha256"] == record["source_sha256"]
                    else "different_source"
                ] += 1
            if not i % 512 or i == len(records):
                print(f"alias_audit arm={arm} read={i}/{len(records)}", flush=True)
        counts[arm] = totals
    # Inspect only the 1,152 existing validation records, never the reserved test block.
    split = schedules.schedule(
        pools, dict(task="shared", validation=1152, seed=36701, mixture="native", steps=1, batch=4)
    )
    validation = split["validation"]
    for row in validation:
        identity, _ = read_context(root, row)
        held.add(identity)
    return dict(
        publications=pins,
        counts=counts,
        distinct_training_contexts=len(train),
        extra_copies=duplicates,
        validation_contexts=len(held),
        shared_validation=len(held & train.keys()),
        suspect_ids_sha256=schedules.digest(suspects),
    ), suspects


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    results, examples = scan(args.pool)
    for name, value in (("aliases", results), ("candidates", examples)):
        with (args.out / f"{name}.json").open("x") as stream:
            print(json.dumps(value, allow_nan=False, indent=2), file=stream)
