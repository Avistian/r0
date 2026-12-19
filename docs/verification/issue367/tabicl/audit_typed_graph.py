"""Verify every local typed graph payload through the trainer's actual window reader."""

import argparse
import hashlib
import json
from collections import Counter
from dataclasses import asdict
from itertools import groupby
from pathlib import Path

import diverse_graph
import numpy as np
import typed_graph as trial
from check_windows import check_support, partition_evidence
from context_study import read
from encoding_study import save
from mixture367 import tabicl_train, training_windows
from replay_origins import sha

DOC = Path(__file__).parent


def distinct(view):
    """Recount with exact row bytes and sets, independently of numpy row grouping."""
    data = np.array(view.values[:3072], copy=True)
    data[data == 0] = 0
    rows = [r.tobytes() for r in data]
    groups = training_windows.partition(view.context_targets, view.classes)
    return [len(set(rows)), *(len({rows[j] for j in g}) for g in groups)]


def check_diversity(row, screened):
    reason = row["reason"]
    annotated = "support_distinct" in row
    if not screened:
        if annotated or reason == "support_repetition":
            raise ValueError("unexpected diversity screen")
        return
    if annotated != (reason in ("accepted", "support_repetition")) or (
        annotated and diverse_graph.enough(row["support_distinct"]) != (reason == "accepted")
    ):
        raise ValueError("incorrect diversity outcome")


def check_prefix(old, new, counts):
    """The first difference must be the old accepted entry with its support counts."""
    cut = len(old) - 1
    expected = diverse_graph.decide(old[cut], counts)
    replace = expected["reason"] == "support_repetition"
    if (
        new[: cut + 1] != [*old[:cut], expected]
        or (len(new) > len(old)) != replace
        or new[-1]["reason"] != "accepted"
    ):
        raise ValueError("changed parent history or replacement")
    return replace


def histories(root):
    with (root / "selection.jsonl").open() as f:
        next(f)
        for _, group in groupby(map(json.loads, f), lambda r: r["request"]["slot"]):
            yield list(group)


def trace(root, header, source):
    original, outcomes, records = stream(source)
    audit = read(source.with_suffix(".json"))
    key = sha((source / "selection.jsonl").read_bytes())
    if (
        "diversity_driver" in original
        or original != audit["header"]
        or outcomes != audit["outcomes"]
        or audit["selection_sha256"] != key
        or audit["split"] != "synthetic training"
        or audit["diagnostic_only"] is not True
        or len(records) != original["stop"] - original["start"]
        or header
        != dict(
            original,
            overflow_driver=sha((DOC / "recover_graph.py").read_bytes()),
            diversity_driver=sha((DOC / "diverse_graph.py").read_bytes()),
            parent_selection_sha256=key,
        )
    ):
        raise ValueError("different parent draw")
    replaced = 0
    extra = 0
    for old, new in zip(histories(source), histories(root), strict=True):
        view, _ = tabicl_train.sample(source, old[-1], 3072, 1024)
        replaced += check_prefix(old, new, distinct(view))
        extra += len(new) - len(old)
    return dict(selection_sha256=key, tables=len(records), replaced=replaced, extra_proposals=extra)


def check_episode(root, row, req):
    if row["task_type"] != req.task or row["vocabulary"] != "declared":
        raise ValueError("unexpected training metadata")
    full, labels = tabicl_train.sample(root, row, 3072, 1024)
    if "support_distinct" in row and distinct(full) != row["support_distinct"]:
        raise ValueError("changed distinct labeled inputs")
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
    screened = "diversity_driver" in header
    if (
        screened != ("parent_selection_sha256" in header)
        or screened
        and (
            not guarded
            or header["diversity_driver"] != sha((DOC / "diverse_graph.py").read_bytes())
        )
    ):
        raise ValueError("different diversity driver")
    slot = header["start"]
    attempt = 0
    accepted = []
    reasons = Counter()
    seen = set()
    for row in rows:
        check_diversity(row, screened)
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


def inspect(root, source=None):
    header, reasons, records = stream(root)
    if ("diversity_driver" in header) != (source is not None):
        raise ValueError("supply the parent batch for a diversity draw only")
    proof = {} if source is None else dict(parent=trace(root, header, source))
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
        **proof,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--source", type=Path, help="Original batch for diversity replay")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    save(args.out, inspect(args.root, args.source))
