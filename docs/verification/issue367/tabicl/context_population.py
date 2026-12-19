"""Publish one context-only replication of the policy carried forward by the primary study."""

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import context_grid as replay
import course_replay
import graph_pool
import matched_coverage as coverage
import matched_design as design
import matched_freeze as freeze
import matched_publish as publish
import matched_table as table
import walkthrough_reference as reference
from mixture367 import typed_bundle, typed_schedule
from official_reference import no_network


def primary(root, seal, name, expected):
    """Reconstruct the carry-forward decision before publishing a second draw."""
    data = (root / "matched-scores.json").read_bytes()
    errors = (root / "matched-scores.csv").read_bytes()
    if table.sha(data) != expected:
        raise ValueError("unexpected primary study digest")
    report = json.loads(data)
    decision = report["decision"]
    score = course_replay.analyze(errors)
    if (
        report["seal"] != seal
        or report["split"] != "development"
        or report["frozen_primary"] is not None
        or report["diagnostic_only"] is not True
        or report["errors_sha256"] != score["errors_sha256"]
        or name not in freeze.NAMES
        or decision["missing"]
        or len(decision["contrasts"]) != 15
        or set(score["ranking"]) != set(course_replay.NAMES)
        or decision["ranking"] != score["ranking"]
        or decision["clear"] != score["clear"]
        or decision["carry_forward"] != name
        or score["choice"] != name
    ):
        raise ValueError("expected the mixed policy selected by the complete primary study")
    return score["errors_sha256"]


def original_entry(board, previous):
    """The new grid's leader cannot replace the original selected policy."""
    entry = board.get(previous["key"])
    if (
        not entry
        or entry["key"] != previous["key"]
        or entry["policy"] != previous["policy"]
        or entry["violations"]
    ):
        raise ValueError("the original policy was changed or lost eligibility")
    return entry


def changes(before, after):
    result = replay.overlap(before, after)
    if result["same_position"] == len(before):
        raise ValueError("unchanged training draw")
    return result


def source_folder(root, measured, item):
    if item.corruption is not None:
        return measured / item.arm
    return root / ("trim" if item.kept else "bank") / item.arm


def certificate(folder, study, seal, name, expected):
    raw = (folder / "selection.json").read_bytes()
    if table.sha(raw) != expected:
        raise ValueError("different replication digest")
    proof = json.loads(raw)
    origin = study["populations"][name]
    repeated = name + "-repeat"
    if (
        proof["diagnostic_only"] is not True
        or proof["source_seal"] != seal
        or set(proof["populations"]) != {repeated}
        or proof["populations"][repeated]["version"] != origin["version"]
        or proof["populations"][repeated]["index_sha256"] == origin["index_sha256"]
        or any(
            proof[k] != study[k]
            for k in ("original_index", "task_order_sha256", "validation_sha256")
        )
    ):
        raise ValueError("unexpected replication of the selected policy")
    return proof


def selected(args, study, report, sources):
    """Reconstruct the physical index from the context measurements before binding files."""
    groups = design.split_sources(sources)
    name = args.name
    saved = args.grid / f"{name}-index.json"
    comparison = name
    if name == "search":
        raw = (args.grid / "grid.jsonl").read_bytes()
        summary = report["search"]
        if table.sha(raw) != summary["grid_sha256"]:
            raise ValueError("changed synthetic grid")
        board = {r["key"]: r for r in map(json.loads, raw.splitlines())}
        original = study["search"]["selected"]
        entry = original_entry(board, original)
        if (
            len(board) != 72
            or original["key"] != summary["originally_selected"]
            or entry["score"] != summary["replay_score"]
        ):
            raise ValueError("unverified original policy")
        if coverage.choose(board) != original["key"]:
            saved = args.grid / "original-policy-index.json"
            comparison = "original_policy"
        rows, options = design.searched(groups, **original["policy"])
        check = coverage.compare(
            coverage.profile(options), entry["coverage"], entry["replacements"]
        )
        if entry != dict(
            key=original["key"],
            policy=original["policy"],
            index_sha256=freeze.digest(rows),
            **check,
        ):
            raise ValueError("different measurements for this policy")
    else:
        draws = design.fixed(groups)
        freeze.verify_fixed(draws)
        rows, options = draws[name]
    if saved.read_bytes() != freeze.compact(rows):
        raise ValueError("different context draw")
    before, _ = freeze.read_draw(args.root / "frozen", study, name)
    shared = changes(before, rows)
    if shared != report["overlap"][comparison]:
        raise ValueError("different intersection with the primary draw")
    return rows, options, shared


def reconstruct(args):
    errors = primary(args.root, args.seal, args.name, args.primary)
    raw = (args.grid / "context-replay.json").read_bytes()
    if table.sha(raw) != args.digest:
        raise ValueError("different replay digest")
    report = json.loads(raw)
    study = freeze.read_seal(args.root / "frozen", args.seal)
    if (
        report["original_seal"] != args.seal
        or report["context_program"] != table.sha(Path(replay.draw.__file__).read_bytes())
        or report["comparison_program"] != table.sha(Path(replay.__file__).read_bytes())
    ):
        raise ValueError("different context remeasurement")
    _, protected = reference.load_pairs(args.bank)
    _, exclude = coverage.discovery(args.bank, protected)
    graph = args.root / "typed-10000"
    held = typed_schedule.monitors(json.loads((graph / "monitors.json").read_bytes()))
    reserved = {r[k] for records in held.values() for r in records for k in typed_schedule.KEYS}
    proof, sources = replay.bank(args.root, args.pool, args.measured, args.seal, exclude | reserved)
    if proof != report["inputs"] or len(sources) != report["physical_sources"]:
        raise ValueError("different context measurements")
    rows, items, shared = selected(args, study, report, sources)
    version = study["populations"][args.name]["version"]
    index = freeze.digest(rows)
    order = {str(s): freeze.order(rows, index, version, s, reserved) for s in (36701, 36702)}
    if order != study["task_order_sha256"]:
        raise ValueError("different optimizer schedule in the repeat")
    info = dict(index_sha256=index, version=version, profile=coverage.profile(items))
    decision = dict(
        diagnostic_only=True,
        primary_sha256=args.primary,
        errors_sha256=errors,
        prior_index=study["populations"][args.name]["index_sha256"],
        program=table.sha(Path(__file__).read_bytes()),
        original_index=study["original_index"],
        source_seal=args.seal,
        replay_sha256=args.digest,
        overlap=shared,
        task_order_sha256=order,
        validation_sha256=typed_schedule.MONITORS,
        populations={args.name + "-repeat": info},
    )
    return decision, rows, items


def verify(folder, rows, workers):
    if workers < 1:
        raise ValueError("expected at least one worker")
    checked = {}
    start = time.monotonic()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = pool.map(partial(publish.inspect, folder), rows, chunksize=8)
        for i, (row, facts) in enumerate(zip(rows, results, strict=True), 1):
            key = publish.check_id(row)
            if key in checked:
                raise ValueError("duplicate training file and vocabulary")
            checked[key] = facts
            if i == 1 or i % 250 == 0:
                print(
                    f"verified={i}/{len(rows)} seconds={time.monotonic() - start:.1f}", flush=True
                )
    return publish.group_counts(rows, checked)


def run(args):
    selection, rows, items = reconstruct(args)
    out = args.out
    name = args.name + "-repeat"
    info = selection["populations"][name]
    folder = out / "selected" / name
    out.mkdir()
    (folder / "ready").mkdir(parents=True)
    graph_pool.copy_validation(args.pool, args.root.parent / "paper-v2-10000-b", folder)
    held = json.loads((folder / "monitors.json").read_bytes())
    typed_bundle.metadata(rows, held, info["index_sha256"])
    freeze.write_new(out / "selection.json", selection)
    freeze.write_new(folder / "index.json", rows)
    key = freeze.digest(selection)
    print("repeat selection", key, flush=True)
    for i, (row, item) in enumerate(zip(rows, items, strict=True), 1):
        home = source_folder(args.root, args.measured, item)
        file = Path("ready") / (row["identity"] + ".npz")
        publish.bind(home / file, folder / file, row["sha256"])
        if i % 1000 == 0:
            print(f"bound={i}/{len(rows)}", flush=True)
    counts, views, groups = verify(folder, rows, args.workers)
    publish.check_totals(counts, info["profile"])
    if counts["masked"] != info["profile"]["counts"]["missing"]:
        raise ValueError("different missingness in the repeat")
    details = dict(index_sha256=info["index_sha256"], counts=counts, views=views, tasks=groups)
    report = dict(diagnostic_only=True, seal=key, populations={name: details})
    receipt = dict(
        diagnostic_only=True,
        split="synthetic training",
        program=dict(version=info["version"]),
        index_sha256=info["index_sha256"],
        validation_sha256=typed_schedule.MONITORS,
        seal=key,
        accepted=counts,
        checks=freeze.digest(report),
    )
    freeze.write_new(folder / "receipt.json", receipt)
    freeze.write_new(folder.parent / "audit.json", report)
    freeze.write_new(
        out / "repeat-decision.json",
        dict(
            selected=args.name,
            primary=args.primary,
            errors=selection["errors_sha256"],
            selection=key,
            seal=args.seal,
            replay=args.digest,
            original=selection["prior_index"],
            index=info["index_sha256"],
        ),
    )
    print("verified", name, key, info["index_sha256"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for path in ("root", "pool", "bank", "measured", "grid", "out"):
        p.add_argument("--" + path, type=Path, required=True)
    p.add_argument("--seal", required=True)
    p.add_argument("--primary", required=True)
    p.add_argument("--digest", required=True)
    p.add_argument("--name", choices=freeze.NAMES, required=True)
    p.add_argument("--workers", type=int, default=1)
    sys.addaudithook(no_network)
    run(p.parse_args())
