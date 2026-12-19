"""Assemble a separate synthetic training pool from preassigned typed graph requests."""

import argparse
import json
import multiprocessing
import sys
from collections import Counter
from pathlib import Path

from audit_typed_graph import check_episode, stream
from context_study import read
from encoding_study import save
from mixture367 import mixture_schedule as schedules
from mixture367.typed_schedule import KEYS, MONITORS, addresses, monitors, training
from official_reference import no_network
from replay_origins import sha


def offline_worker():
    import torch

    sys.addaudithook(no_network)
    torch.set_num_threads(1)


def ordered(check, inputs, workers):
    """Workers only read inputs. Keep every write and reduction in the original order."""
    if type(workers) is not int or workers < 1:
        raise ValueError("expected a positive worker count")
    if workers == 1:
        yield from map(check, inputs)
        return
    with multiprocessing.get_context("spawn").Pool(workers, initializer=offline_worker) as pool:
        yield from pool.imap(check, inputs)


def inspect_record(record):
    return check_episode(*record)


def ranges():
    """Each full shard covers all 48 cells eight times."""
    return [(768 + 384 * i, 1152 + 384 * i) for i in range(26)] + [(10752, 10800)]


def published(root):
    """Verify the exact index bytes, every slot and the task assignments before analysis."""
    receipt = read(root / "receipt.json")
    raw = (root / "index.json").read_bytes()
    if (
        receipt["split"] != "synthetic training"
        or receipt["diagnostic_only"] is not True
        or sha(raw) != receipt["index_sha256"]
    ):
        raise ValueError("unexpected synthetic publication")
    rows = json.loads(raw)
    training(rows, receipt["index_sha256"], 36701)
    return receipt, rows


def verify_slice(root, bounds):
    header, outcomes, records = stream(root)
    saved = read(root.with_suffix(".json"))
    if (
        header != saved["header"]
        or header["start"] != bounds[0]
        or header["stop"] != bounds[1]
        or header["attempts"] != 128
        or saved["selection_sha256"] != sha((root / "selection.jsonl").read_bytes())
        or saved["outcomes"] != outcomes
        or saved["accepted"]["tables"] != len(records)
        or saved["accepted"]["query_targets"] != len(records) * 1024
        or saved["split"] != "synthetic training"
        or saved["diagnostic_only"] is not True
    ):
        raise ValueError("unexpected proposal batch")
    return saved, records


def parent_receipt(parent, proof, digest, selected):
    if (
        sha((parent / "selection.jsonl").read_bytes()) != digest
        or proof["selection_sha256"] != digest
        or proof["tables"] != selected
        or not 0 <= proof["replaced"] <= selected
        or proof["extra_proposals"] < proof["replaced"]
    ):
        raise ValueError("unmatched parent selection for the diversity screen")
    return proof


def collect(root):
    chosen = set(addresses())
    fixed = None
    results, parts, groups = [], [], {}
    guarded = {}
    parents = {}
    all_outcomes = Counter()
    seen = set()
    for i, bounds in enumerate(ranges()):
        path = root / f"s{i:02d}"
        saved, records = verify_slice(path, bounds)
        all_outcomes.update(saved["outcomes"])
        parts.append(saved["selection_sha256"])
        version = {k: v for k, v in saved["header"].items() if k not in ("start", "stop")}
        if "overflow_driver" in version:
            guarded[path.name] = version.pop("overflow_driver")
        if "diversity_driver" in version:
            parents[path.name] = parent_receipt(
                root.parent / "graph-candidate" / path.name,
                saved["parent"],
                version.pop("parent_selection_sha256"),
                len(records),
            )
        if i and version != fixed:
            raise ValueError("different proposal environment")
        fixed = version
        for row, req in records:
            if req.slot not in chosen:
                continue
            if any(row[k] in seen for k in KEYS):
                raise ValueError("repeated graph")
            seen.update(row[k] for k in KEYS)
            results.append((path, row, req))
        print(f"shards={i + 1}/27 selected={len(results)}", flush=True)
    if [r.slot for _, _, r in results] != addresses():
        raise ValueError("one or more assigned slots exhausted the proposal cap")
    report = dict(
        program=fixed, proposals=all_outcomes, logs=parts, groups=groups, overflow_drivers=guarded
    )
    if parents:
        report["parents"] = parents
    return results, report


def copy_validation(pool, control, out):
    held = monitors(read(control / "schedule.json"))
    for panel in held.values():
        for r in panel:
            path = Path(r["arm"]) / "pool" / "ready" / (r["identity"] + ".npz")
            data = (pool / path).read_bytes()
            if r["block"] != 94 or sha(data) != r["sha256"]:
                raise ValueError("unverified validation example")
            (out / path).parent.mkdir(exist_ok=True, parents=True)
            with (out / path).open("xb") as target:
                target.write(data)
    with (out / "monitors.json").open("x") as f:
        json.dump(held, f, separators=(",", ":"), sort_keys=True, allow_nan=False)


def assemble(root, pool, control, out, workers=1):
    records, report = collect(root)
    legacy, pins = schedules.read_pools(pool)
    exclude = {r[k] for rows in legacy.values() for r in rows for k in KEYS}
    if any(row[k] in exclude for _, row, _ in records for k in KEYS):
        raise ValueError("overlap with S1 inventory")
    out.mkdir(exist_ok=False)
    (out / "ready").mkdir()
    copy_validation(pool, control, out)
    rows = []
    counts = Counter()
    classes = Counter()
    actual = Counter()
    inspected = ordered(inspect_record, records, workers)
    for i, ((path, row, req), info) in enumerate(zip(records, inspected, strict=True), 1):
        counts.update(info)
        for role in (req.task, f"quarters={req.quarters}", f"width={req.width}"):
            report["groups"].setdefault(role, Counter()).update(info)
        classes[req.classes] += 1
        fraction = info["categorical_features"] / info["features"]
        actual["none" if not fraction else "all" if fraction == 1 else "mixed"] += 1
        file = row["identity"] + ".npz"
        payload = (path / "ready" / file).read_bytes()
        if sha(payload) != row["sha256"]:
            raise ValueError("payload changed after reading the episode")
        with (out / "ready" / file).open("xb") as target:
            target.write(payload)
        rows.append(
            dict(
                slot=req.slot,
                seed=req.seed,
                width=req.width,
                quarters=req.quarters,
                classes=req.classes,
                **{k: row[k] for k in (*KEYS, "vocabulary", "task_type", "active")},
            )
        )
        if i % 250 == 0:
            print(f"verified={i}/10000 views={i * 4} targets={i * 1024}", flush=True)
    if (
        len(rows) != counts["tables"]
        or len(rows) != 10000
        or counts["query_targets"] != 10240000
        or counts["context_rows"] != 30720000
        or counts["binary_views"] != 3334 * 4
        or counts["multiclass_views"] != 3333 * 4
        or counts["regression_views"] != 3333 * 4
        or counts["categorical_tables"] != 7500
    ):
        raise ValueError("unexpected effective training mix")
    with (out / "index.json").open("x") as f:
        json.dump(rows, f, separators=(",", ":"), sort_keys=True, allow_nan=False)
    digest = sha((out / "index.json").read_bytes())
    save(
        out / "receipt.json",
        dict(
            split="synthetic training",
            diagnostic_only=True,
            index_sha256=digest,
            assigned_sha256=schedules.digest(addresses()),
            validation_sha256=MONITORS,
            legacy_publications=pins,
            accepted=counts,
            classes=classes,
            composition=actual,
            **report,
        ),
    )


if __name__ == "__main__":
    sys.addaudithook(no_network)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    assemble(**vars(parser.parse_args()))
