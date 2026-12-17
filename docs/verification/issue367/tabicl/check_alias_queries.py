"""Check selected single-feature shortcuts on synthetic training queries. No filtering here."""

import argparse
import hashlib
import io
import json
from collections import Counter
from pathlib import Path

import numpy as np
from context_study import read
from mixture367 import mixture_schedule as schedules


def fit(x, y, classification):
    """Fit the first matching relation to labeled rows only."""
    a, b = int(y.argmin()), int(y.argmax())
    for j in range(x.shape[1]):
        t = x[:, j]
        if not np.isfinite(t).all():
            continue
        if classification:
            mapping = set(zip(t, y, strict=True))
            if len(mapping) == len(set(y)) == len(set(t)):
                return j, dict(mapping)
        elif t[a] != t[b]:
            normalized = (t - t[a]) / (t[b] - t[a])
            if np.allclose(normalized, (y - y[a]) / (y[b] - y[a]), rtol=0, atol=1e-6):
                return j, (t[a], t[b], y[a], y[b])
    raise ValueError("could not reconstruct a context-only relation")


def predict(test, target, rule):
    if isinstance(rule, dict):
        return np.array([rule.get(v) == truth for v, truth in zip(test, target, strict=True)])
    lo, hi, a, b = rule
    prediction = a + (test - lo) / (hi - lo) * (b - a)
    return np.isclose(prediction, target, rtol=0, atol=1e-6 * abs(b - a))


def check(pool, row):
    path = pool / row["arm"] / "pool/ready" / (row["identity"] + ".npz")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != row["sha256"]:
        raise ValueError("changed synthetic file")
    with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
        meta = json.loads(archive["metadata"].tobytes())
        n = meta["context_count"]
        x = archive["values"].astype(np.float64)
        tags = archive["tags"]
    x[tags != 1] = np.nan
    y = np.asarray(meta["context_targets"], dtype=float)
    j, rule = fit(x[:n], y, bool(meta["classes"]))
    verdict = predict(x[n:, j], np.asarray(meta["query_targets"], dtype=float), rule)
    if n != 3072 or len(verdict) != 1024 or row["block"] not in range(86, 94):
        raise ValueError("unexpected training split")
    return verdict


def scan(pool, root):
    inventory = read(root / "aliases.json")
    suspects = read(root / "candidates.json")
    by_kind = {k: Counter() for k in ("direct_numeric", "recode_only", "affine_only")}
    sets, _ = schedules.read_pools(pool)
    if inventory["suspect_ids_sha256"] != schedules.digest(suspects):
        raise ValueError("context candidates changed")
    by_id = {}
    for arm, records in schedules.eligible(sets, "shared", range(86, 94)).items():
        for row in records:
            identity = row["identity"]
            if identity not in suspects:
                continue
            (kind,) = [k for k in by_kind if suspects[identity].get(k)]
            verdict = check(pool, row)
            by_id[identity] = dict(
                kind=kind, full=int(verdict.sum()), prefix=int(verdict[:32].sum())
            )
            by_kind[kind].update(
                tables=1,
                full_perfect=int(verdict.all()),
                prefix_perfect=int(verdict[:32].all()),
                full_errors=int((~verdict).sum()),
                prefix_errors=int((~verdict[:32]).sum()),
            )
        print(arm, by_kind, flush=True)
    if set(by_id) != set(suspects):
        raise ValueError("incomplete alias replay")
    exposure = {}
    for name in ("support-a", "support-b", "support1536-a", "support1536-b"):
        plan = read(root / name / "schedule.json")
        affected = [by_id[r["identity"]] for r in plan["training"] if r["identity"] in by_id]
        exposure[name] = dict(
            total=len(plan["training"]),
            flags=len(affected),
            matches_32=sum(v["prefix"] == 32 for v in affected),
            matches_1024=sum(v["full"] == 1024 for v in affected),
        )
    return dict(
        observation_only=True,
        context_digest=schedules.digest(suspects),
        results=by_kind,
        exposure=exposure,
        query_summary_digest=schedules.digest(by_id),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    result = scan(args.pool, args.root)
    with (args.root / "alias-queries.json").open("x") as stream:
        print(json.dumps(result, indent=2, allow_nan=False), file=stream)
