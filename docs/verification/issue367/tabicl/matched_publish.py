"""Publish only the sealed synthetic choices after checking every ordered training window."""

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import coverage_receipt
import graph_pool
import matched_freeze as freeze
import task_inputs
import torch
from matched_table import sha
from mixture367 import (
    tabicl_reference,
    tabicl_train,
    training_windows,
    typed_bundle,
    typed_schedule,
)
from official_reference import no_network


def check_id(row):
    """Reuse a packing check only when both the exact payload and output order agree."""
    k = row["classes"]
    slot = row["slot"]
    if k != typed_schedule.class_count(slot):
        raise ValueError("unexpected class count at publication")
    return freeze.digest([row["sha256"], typed_schedule.class_order(slot) if k else None])


def bind(src, target, expected):
    if src.resolve() != src.absolute() or not src.is_file():
        raise ValueError("unexpected selected source path")
    typed_bundle.check_table(src.read_bytes(), expected)
    target.hardlink_to(src)


def check_totals(actual, profile):
    checks = dict(
        tables=10000,
        windows=40000,
        query_targets=10240000,
        features=profile["columns"],
        binary=3334,
        multiclass=3333,
        regression=3333,
        typed=profile["counts"]["typed"],
        wide=profile["counts"]["wide"],
    )
    if any(actual[k] != n for k, n in checks.items()):
        raise ValueError("different physical or packed exposure")


def make(root, pool, key, folder):
    frozen = root / "frozen"
    seal = freeze.read_seal(frozen, key)
    folder.mkdir()
    union = {}
    for name in freeze.NAMES:
        rows, evidence = freeze.read_draw(frozen, seal, name)
        out = folder / name
        (out / "ready").mkdir(parents=True)
        graph_pool.copy_validation(pool, root.parent / "paper-v2-10000-b", out)
        held = json.loads((out / "monitors.json").read_bytes())
        pin = seal["populations"][name]["index_sha256"]
        typed_bundle.metadata(rows, held, pin)
        for i, (row, info) in enumerate(zip(rows, evidence, strict=True), 1):
            area = "trim" if info["kept"] else "bank"
            source = root / area / info["arm"]
            path = Path("ready") / (row["identity"] + ".npz")
            bind(source / path, out / path, row["sha256"])
            union.setdefault(check_id(row), dict(name=name, row=row))
            if i % 1000 == 0:
                print(f"bind={name} checked={i}/{len(rows)}", flush=True)
        freeze.write_new(out / "index.json", rows)
    manifest = dict(seal=key, inputs=union)
    freeze.write_new(folder / "jobs.json", manifest)
    print(f"checks={len(union)} jobs_sha256={freeze.digest(manifest)}", flush=True)


def inspect(root, row):
    actual = row.copy()
    if row["classes"]:
        actual["class_order"] = typed_schedule.class_order(row["slot"])
    view, labels = tabicl_train.training_episode(root, actual, 1024)
    if (
        len(view.classes) != row["classes"]
        or view.task_type != row["task_type"]
        or len(view.features) != row["active"]
        or len(view.query_ids) != 1024
    ):
        raise ValueError("changed task, width or class count")
    result = coverage_receipt.check_windows(view, labels)
    training = Counter()
    details = Counter()
    for window, _ in training_windows.views(view, labels, range(4)):
        tabicl_reference.coverage(training, window)
        details.update(task_inputs.describe(window))
    result.update({f"view_{k}": n for k, n in training.items()})
    result.update({f"task_{k}": n for k, n in details.items()})
    cats = sum(c.kind == "categorical" for c in view.features)
    result.update(
        tables=1,
        features=len(view.features),
        categories=cats,
        typed=int(cats > 0),
        wide=int(len(view.features) > 64),
        masked=int((view.tags[:3072] == 0).any()),
        **{view.task_type: 1},
    )
    return result


def group_counts(rows, checked):
    """Reconcile the independent per-task input summary with each packed table."""
    counts = Counter()
    views = Counter()
    groups = {name: Counter() for name in task_inputs.TASKS}
    for row in rows:
        entry = checked[check_id(row)]
        task = row["task_type"]
        measured = {k[5:]: n for k, n in entry.items() if k.startswith("view_")}
        details = {k[5:]: n for k, n in entry.items() if k.startswith("task_")}
        if (
            measured.get(task) != 4
            or details.get("below_20pct", 0) != entry["rare_windows"]
            or any(details.get(k) != n for k, n in measured.items() if k != task)
        ):
            raise ValueError("different window counts for the same training table")
        counts.update({k: n for k, n in entry.items() if not k.startswith(("task_", "view_"))})
        views.update(measured)
        groups[task].update(details)
    task_inputs.check(groups, views)
    return counts, views, groups


def partition(jobs, rank, parts):
    return dict(
        jobs=jobs,
        rank=rank,
        parts=parts,
        code=sha(Path(__file__).read_bytes()),
        description=sha(Path(task_inputs.__file__).read_bytes()),
    )


def job_list(folder, expected):
    raw = (folder / "jobs.json").read_bytes()
    if sha(raw) != expected:
        raise ValueError("changed publication jobs")
    jobs = json.loads(raw)
    if not 13500 <= len(jobs["inputs"]) <= 23500:
        raise ValueError("unexpected job count")
    return jobs


def check_jobs(folder, expected, parts, rank):
    if not 0 <= rank < parts <= 32:
        raise ValueError("unexpected publication partition")
    started = time.monotonic()
    jobs = job_list(folder, expected)
    ordered = list(jobs["inputs"].items())[rank::parts]
    path = folder / f"checked-{rank}-of-{parts}.jsonl"
    header = partition(expected, rank, parts)
    if path.exists():
        raw = path.read_bytes()
        first, *done = map(json.loads, raw.splitlines())
        if (
            not raw.endswith(b"\n")
            or first != header
            or len(done) > len(ordered)
            or [r["key"] for r in done] != [k for k, _ in ordered[: len(done)]]
        ):
            raise ValueError("different partial audit")
    else:
        path.write_text(json.dumps(header) + "\n")
        done = []
    with path.open("a") as f:
        for i, (k, item) in enumerate(ordered[len(done) :], len(done) + 1):
            if k != check_id(item["row"]) or item["name"] not in freeze.NAMES:
                raise ValueError("unrecognized table")
            counts = inspect(folder / item["name"], item["row"])
            print(json.dumps(dict(key=k, counts=counts), sort_keys=True), file=f, flush=True)
            if i % 100 == 0 or i in (1, len(ordered)):
                seconds = time.monotonic() - started
                print(f"part={rank} checked={i}/{len(ordered)} seconds={seconds:.1f}", flush=True)
    print("verified", sha(path.read_bytes()))


def collect(folder, jobs, parts):
    expected = freeze.digest(jobs)
    hashes = {}
    counts = {}
    for rank in range(parts):
        path = folder / f"checked-{rank}-of-{parts}.jsonl"
        raw = path.read_bytes()
        header, *rows = map(json.loads, raw.splitlines())
        if (
            header != partition(expected, rank, parts)
            or not raw.endswith(b"\n")
            or [r["key"] for r in rows] != list(jobs["inputs"])[rank::parts]
        ):
            raise ValueError("unrecognized publication audit")
        for r in rows:
            if r["counts"]["windows"] != 4 or r["counts"]["query_targets"] != 1024:
                raise ValueError("incomplete audited source")
            counts[r["key"]] = r["counts"]
        hashes[path.name] = sha(raw)
    if set(counts) != set(jobs["inputs"]):
        raise ValueError("incomplete publication audit")
    return counts, hashes


def finish(root, folder, expected, parts):
    jobs = job_list(folder, expected)
    counts, hashes = collect(folder, jobs, parts)
    frozen = root / "frozen"
    seal = freeze.read_seal(frozen, jobs["seal"])
    report = dict(
        diagnostic_only=True,
        jobs=expected,
        seal=jobs["seal"],
        unique=len(counts),
        partitions=hashes,
        populations={},
    )
    receipts = {}
    for name in freeze.NAMES:
        current = folder / name
        raw = (current / "index.json").read_bytes()
        info = seal["populations"][name]
        rows = json.loads(raw)
        if sha(raw) != info["index_sha256"]:
            raise ValueError("different selected index")
        held = json.loads((current / "monitors.json").read_bytes())
        typed_bundle.metadata(rows, held, sha(raw))
        actual, views, groups = group_counts(rows, counts)
        check_totals(actual, info["profile"])
        if actual["masked"] != info["profile"]["counts"]["missing"]:
            raise ValueError("changed missingness")
        report["populations"][name] = dict(
            index_sha256=sha(raw), counts=actual, views=views, tasks=groups
        )
        receipts[name] = dict(
            diagnostic_only=True,
            split="synthetic training",
            program=dict(version=info["version"]),
            index_sha256=sha(raw),
            validation_sha256=typed_schedule.MONITORS,
            seal=jobs["seal"],
            accepted=actual,
        )
    for name, value in receipts.items():
        freeze.write_new(folder / name / "receipt.json", dict(value, checks=freeze.digest(report)))
    freeze.write_new(folder / "audit.json", report)
    print("verified", freeze.digest(report), len(counts))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=("make", "check", "finish"))
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--pool", type=Path)
    ap.add_argument("--digest", required=True, help="seal for make, jobs digest for check/finish")
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--rank", type=int, default=0)
    args = ap.parse_args()
    sys.addaudithook(no_network)
    torch.set_num_threads(1)
    directory = args.root / "selected"
    if args.action == "make":
        if not args.pool:
            ap.error("make requires the S1 synthetic pool")
        make(args.root, args.pool, args.digest, directory)
    elif args.action == "check":
        check_jobs(directory, args.digest, args.parts, args.rank)
    else:
        finish(args.root, directory, args.digest, args.parts)
