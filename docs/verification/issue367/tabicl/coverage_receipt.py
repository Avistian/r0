"""Audit disjoint supplement selections and check the actual training windows offline."""

import argparse
import hashlib
import json
import sys
from collections import Counter
from dataclasses import asdict
from itertools import groupby
from pathlib import Path

import coverage_draw
import coverage_rare
import numpy as np
import torch
import typed_graph
from check_graph_values import label_counts, local_encoder
from check_windows import check_support, partition_evidence
from encoding_study import save
from mixture367 import coverage_policy as policy
from mixture367 import tabicl_train, training_windows
from official_reference import no_network
from replay_origins import sha

from r0.modules.model.lib.preprocessing import pack

ARCHIVE = "468df4deffffb6f386d16915a989dee93acd9f3373262a5ddf6927ca59952831"


def history(index, rows, cap):
    if not rows or len(rows) > cap:
        raise ValueError("unexpected proposal count")
    for j, r in enumerate(rows):
        if r["request"] != json.loads(json.dumps(asdict(policy.request(index, j)))):
            raise ValueError("different proposal")
        if r["reason"] == "accepted" and j != len(rows) - 1:
            raise ValueError("retry after admission")
        if (r["reason"] == "accepted") != ("sha256" in r):
            raise ValueError("unexpected payload")
    if rows[-1]["reason"] == "accepted":
        return rows[-1]
    if len(rows) != cap:
        raise ValueError("short proposal log")
    return None


def recheck(values):
    actual = [v for v in values if v is not None]
    if not all(np.isfinite(v) for v in actual):
        raise ValueError("invalid difficulty measurement")
    return dict(
        selected=len(values),
        undefined=len(values) - len(actual),
        weak=sum(v < 0.02 for v in actual),
        still_in_band=sum(0.02 <= v < 0.15 for v in actual),
        higher=sum(v >= 0.15 for v in actual),
        median=float(np.median(actual)) if actual else None,
    )


def intake(folder):
    path = folder / "selection.jsonl"
    head, *records = list(map(json.loads, path.read_bytes().splitlines()))
    programs = [Path(mod.__file__) for mod in (coverage_draw, typed_graph, policy)]
    positions = range(head["start"], head["stop"])
    if "plan" in head:
        if head["plan"] != coverage_rare.PLAN or head["attempts"] != 128:
            raise ValueError("unexpected supplemental plan")
        programs.append(Path(coverage_rare.__file__))
        positions = coverage_rare.positions(head["start"], head["stop"])
    elif not 0 <= head["start"] < head["stop"] <= 80000:
        raise ValueError("unexpected supplement range")
    if (
        head["programs"] != {p.name: sha(p.read_bytes()) for p in programs}
        or head["archive"] != ARCHIVE
        or head["hash_seed"] != 0
        or head["version"] != policy.VERSION
        or not 1 <= head["attempts"] <= 256
    ):
        raise ValueError("different coverage generator or ledger")
    accepted = []
    missing = []
    groups = groupby(records, key=lambda r: r["request"]["slot"])
    for index, (slot, group) in zip(positions, groups, strict=True):
        if slot != policy.BASE + index:
            raise ValueError("unexpected slot")
        result = history(index, list(group), head["attempts"])
        if result is None:
            missing.append(index)
        else:
            accepted.append(result)
    files = {p.name for p in (folder / "ready").iterdir()}
    if files != {r["identity"] + ".npz" for r in accepted} or len(files) != len(accepted):
        raise ValueError("unexpected supplemental inputs")
    return dict(
        sha256=sha(path.read_bytes()),
        start=head["start"],
        stop=head["stop"],
        outcomes=Counter(r["reason"] for r in records),
        unfilled=missing,
    ), accepted


def restore(view, targets, row, req):
    keep = row["kept"]
    low, high = policy.RANGES[req.band]
    if (
        not low <= len(keep) <= high
        or keep != sorted(set(keep))
        or keep[0] < 0
        or keep[-1] >= req.width
        or len(keep) != row["active"]
        or view.values.shape != (4096, len(keep))
        or view.classes != tuple(map(str, range(req.classes)))
        or view.task_type != req.task
        or row["task_type"] != req.task
        or row["vocabulary"] != "declared"
    ):
        raise ValueError("different requested shape or target")
    levels = tuple(req.levels[j] for j in keep)
    x = view.values.astype(np.float32, copy=True)
    missing = view.tags == 0
    x[missing] = np.nan
    for j, limit in enumerate(levels):
        ok = ~missing[:, j]
        kind = "categorical" if limit else "continuous"
        if view.features[j].kind != kind or np.any(view.tags[ok, j] != (3 if limit else 1)):
            raise ValueError("unexpected column type")
        if limit:
            codes = np.asarray(view.strings, dtype=np.float32)[x[ok, j].astype(np.intp)]
            if not np.all((codes >= 0) & (codes < limit) & (codes == np.floor(codes))):
                raise ValueError("category code outside requested range")
            x[ok, j] = codes
    y = np.asarray([*view.context_targets, *targets], dtype=np.int64 if req.classes else np.float32)
    identity = f"{policy.VERSION}-{req.seed}-{row['source_sha256']}"
    h = hashlib.sha256(identity.encode())
    h.update(str((req.slot, policy.N, levels, bool(req.classes), x.shape)).encode())
    h.update(x.tobytes())
    h.update(y.tobytes())
    if h.hexdigest() != row["identity"]:
        raise ValueError("changed table identity")
    return x, y, levels


@torch.inference_mode()
def check_windows(full, labels):
    net = local_encoder()
    counts = Counter()
    parts = list(training_windows.views(full, labels, range(4)))
    partition_evidence(full, labels, parts)
    for view, targets in parts:
        check_support(view)
        packed = pack(view, net.packing, torch.device("cpu"))
        values = net._values(packed)
        missing = view.tags == 0
        if not torch.isfinite(values).all() or not np.array_equal(
            packed.state.numpy() != 0, missing
        ):
            raise ValueError("invalid packed values or missingness")
        observed = np.where(missing, 0, view.values)
        keys = np.ascontiguousarray(np.column_stack([observed[:768], view.tags[:768]]))
        if len({r.tobytes() for r in keys}) < 384:
            raise ValueError("insufficient window diversity")
        labels_checked = label_counts(view, targets, packed)
        counts.update(
            windows=1,
            query_targets=len(targets),
            rare_windows=labels_checked.get("minority_below_20pct", 0),
            missing_cells=int(missing.sum()),
            missing_queries=int(missing[768:].sum()),
        )
    return counts


def inspect(folder, row):
    index = row["request"]["slot"] - policy.BASE
    req = policy.request(index, row["request"]["attempt"])
    view, labels = tabicl_train.sample(folder, row, 3072, 1024)
    x, y, levels = restore(view, labels, row, req)
    cat = np.asarray(levels) > 0
    masked = bool(np.isnan(x[:3072]).any())
    incomplete = bool(np.isnan(x[:3072, cat]).any())
    counts = check_windows(view, labels)
    if (
        bool(req.rate) != masked
        or bool(req.quarters) != bool(cat.any())
        or incomplete != (masked and bool(cat.any()))
        or (req.rare and counts["rare_windows"] != 4)
    ):
        raise ValueError("lost required coverage")
    for check in (False, True):
        if (not check and req.hard) or (check and not req.classes):
            value = coverage_draw.difficulty(x[:3072], y[:3072], req.seed, check)
            if value != row["recheck" if check else "difficulty"]:
                raise ValueError("different difficulty score")
            if not check and (value is None or not policy.hard_enough(value)):
                raise ValueError("wrong difficulty band")
    counts.update(
        tables=1,
        narrow=int(len(levels) < 5),
        wide=int(len(levels) > 64),
        wider_than_128=int(len(levels) > 128),
        categorical=int(cat.any()),
        categories=int(cat.sum()),
        all_categorical=int(cat.all()),
        masked=int(masked),
        missing_categories=int(incomplete),
        required_rare=int(req.rare),
        required_hard=int(req.hard),
        **{req.task: 1},
    )
    return counts


def audit(folders):
    seen = set()
    counts = Counter()
    draws = []
    probes = []
    slots = set()
    for folder in folders:
        receipt, records = intake(folder)
        draws.append(receipt)
        positions = set(range(receipt["start"], receipt["stop"]))
        if positions & slots:
            raise ValueError("overlapping supplement selections")
        slots.update(positions)
        for row in records:
            for k in ("identity", "sha256", "source_sha256"):
                if row[k] in seen:
                    raise ValueError("duplicate training task")
                seen.add(row[k])
            counts.update(inspect(folder, row))
            if row["request"]["hard"]:
                probes.append(row["recheck"])
            if counts["tables"] % 12 == 0:
                print(f"verified={counts['tables']}", flush=True)
    return dict(
        diagnostic_only=True,
        split="synthetic supplement",
        draws=draws,
        accepted=counts,
        extra_difficulty_check=recheck(probes),
    )


if __name__ == "__main__":
    sys.addaudithook(no_network)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("folders", nargs="+", type=Path)
    args = parser.parse_args()
    save(args.out, audit(args.folders))
