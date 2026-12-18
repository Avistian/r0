"""Verify every local typed graph payload through the trainer's actual window reader."""

import argparse
import hashlib
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np
import typed_graph as trial
from check_windows import check_support, partition_evidence
from context_study import read
from encoding_study import save
from mixture367 import tabicl_train
from replay_origins import sha

DOC = Path(__file__).parent


def check_episode(root, row, req):
    if row["task_type"] != req.task or row["vocabulary"] != "declared":
        raise ValueError("unexpected training metadata")
    full, labels = tabicl_train.sample(root, row, 3072, 1024)
    kept = row["kept"]
    if (
        not kept
        or kept != sorted(set(kept))
        or kept[0] < 0
        or kept[-1] >= req.width
        or len(kept) != row["active"]
        or full.task_type != req.task
        or full.classes != tuple(map(str, range(req.classes)))
        or full.values.shape != (4096, len(kept))
    ):
        raise ValueError("unexpected training metadata")
    limits = tuple(req.levels[i] for i in kept)
    x = full.values.astype(np.float32, copy=True)
    levels = []
    for i, size in enumerate(limits):
        kind = "categorical" if size else "continuous"
        if full.features[i].kind != kind or np.any(full.tags[:, i] != (3 if size else 1)):
            raise ValueError("changed observation type")
        if size:
            x[:, i] = np.asarray(full.strings)[x[:, i].astype(np.intp)].astype(np.float32)
            if np.any(x[:, i] != np.floor(x[:, i])) or x[:, i].min() < 0 or x[:, i].max() >= size:
                raise ValueError("invalid categorical observation")
        levels.append(len(np.unique(x[:3072, i])) if size else 0)
    if levels != row["levels"] or (req.quarters and not any(levels)):
        raise ValueError("unexpected training metadata for category counts")
    y = np.asarray([*full.context_targets, *labels], dtype=np.int64 if req.classes else np.float32)
    identity = f"{trial.VERSION}-{req.seed}-{row['source_sha256']}"
    h = hashlib.sha256(identity.encode())
    h.update(str((req.slot, 3072, limits, bool(req.classes), x.shape)).encode())
    h.update(x.tobytes())
    h.update(y.tobytes())
    if h.hexdigest() != row["identity"] or np.any(np.ptp(x[:3072], axis=0) == 0):
        raise ValueError("changed observation identity or constant column")
    parts = [tabicl_train.sample(root, dict(row, window=i), 768, 256) for i in range(4)]
    partition_evidence(full, labels, parts)
    counts = Counter(
        tables=1,
        features=len(limits),
        categorical_features=sum(k > 0 for k in limits),
        categorical_tables=int(any(limits)),
        above_16=sum(k > 16 for k in levels),
        above_32=sum(k > 32 for k in levels),
        above_128=sum(k > 128 for k in levels),
        above_256=sum(k > 256 for k in levels),
    )
    for view, targets in parts:
        check_support(view)
        counts.update(query_targets=len(targets), context_rows=view.context_count)
        counts[f"{req.task}_views"] += 1
        high = sum(
            len(np.unique(view.values[:768, i])) > 32 for i, size in enumerate(limits) if size > 32
        )
        counts.update(views_above_32=int(high > 0), columns_above_32=high)
        if req.classes == 2:
            minority = min(Counter(view.context_targets).values())
            counts.update(below_20pct=int(minority < 0.2 * 768), below_10pct=int(minority < 76.8))
    return counts


def stream(root):
    path = root / "selection.jsonl"
    with path.open() as f:
        header = json.loads(next(f))
        rows = list(map(json.loads, f))
    if (
        header["version"] != trial.VERSION
        or header["archive"] != read(DOC / "category-origins.json")["evidence"]["header"]["archive"]
        or header["program"] != sha(Path(trial.__file__).read_bytes())
        or header["hash_seed"] != 0
        or not 1 <= header["attempts"] <= 256
        or not 0 <= header["start"] < header["stop"]
    ):
        raise ValueError("different proposal generator")
    guarded = "overflow_driver" in header
    if guarded and header["overflow_driver"] != sha((DOC / "recover_graph.py").read_bytes()):
        raise ValueError("different overflow recovery driver")
    slot = header["start"]
    attempt = 0
    accepted = []
    reasons = Counter()
    seen = set()
    for row in rows:
        req = trial.proposal(slot, attempt)
        expected = json.loads(json.dumps(asdict(req)))
        if slot >= header["stop"] or row["request"] != expected:
            raise ValueError("proposal address or type changed")
        if row["source_sha256"] in seen and row["reason"] == "accepted":
            raise ValueError("repeated accepted graph source")
        seen.add(row["source_sha256"])
        reasons[row["reason"]] += 1
        if row["reason"] == "accepted":
            accepted.append((row, req))
        elif "sha256" in row:
            raise ValueError("rejected graph has a payload")
        elif row["reason"] == "filter_overflow" and (
            not guarded
            or req.task != "regression"
            or type(row.get("nonfinite_baseline_squares")) is not int
            or not 0 <= row["nonfinite_baseline_squares"] <= trial.N
            or type(row.get("max_context_abs")) is not float
            or not 0 < row["max_context_abs"] < float("inf")
        ):
            raise ValueError("unverified filter overflow recovery")
        attempt += 1
        if attempt == header["attempts"] or row["reason"] == "accepted":
            slot += 1
            attempt = 0
    files = {f.stem for f in (root / "ready").iterdir()}
    if (
        slot != header["stop"]
        or len(files) != len(accepted)
        or files != {r["identity"] for r, _ in accepted}
        or len({r["sha256"] for r, _ in accepted}) != len(accepted)
    ):
        raise ValueError("missing, duplicate or unaccounted graph payload")
    return header, reasons, accepted


def inspect(root):
    header, reasons, records = stream(root)
    total = Counter()
    breakdown = {}
    seeds = set()
    for i, (row, req) in enumerate(records, 1):
        info = check_episode(root, row, req)
        total.update(info)
        for group in (req.task, f"quarters={req.quarters}"):
            breakdown.setdefault(group, Counter()).update(info)
        seeds.add(req.seed)
        if i % 24 == 0 or i == len(records):
            print(f"verified={i}/{len(records)}", flush=True)
    if not records or len(seeds) != len(records) or total["query_targets"] != len(records) * 1024:
        raise ValueError("incomplete or duplicated sample")
    return dict(
        diagnostic_only=True,
        split="synthetic training",
        header=header,
        selection_sha256=sha((root / "selection.jsonl").read_bytes()),
        outcomes=reasons,
        accepted=total,
        groups=breakdown,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    save(args.out, inspect(args.root))
