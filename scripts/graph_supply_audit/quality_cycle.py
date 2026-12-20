"""Audit one C128M6 CPU cycle against the frozen, selected synthetic bank.

Use only retained synthetic operator inputs. The archived full-support
statistics are descriptive and were used in selection. Re-estimate on
matched short supports to separate the effect of shrinking the samples.
"""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import numpy as np
from graph_supply.demand import context_size
from graph_supply.observation import RECIPE

from . import contexts, observation, quality, report, soak


def samples(folder, receipt, batch, accepted):
    if batch["input_sha256"] != receipt["input_sha256"]:
        raise ValueError("unmatched reconstruction receipt")
    path = folder / f"support-{receipt['gid']}.npz"
    if contexts.digest(path) != receipt["context_sha256"]:
        raise ValueError("support digest changed")
    with np.load(path, allow_pickle=False) as archive:
        arrays = [archive[k] for k in ("slots", "classes", "levels", "values", "targets")]
    if any(len(a) != receipt["tables"] for a in arrays) or arrays[0].tolist() != batch["slots"]:
        raise ValueError("wrong sample order or count")
    for slot, classes, levels, x, y in zip(*arrays, strict=True):
        job = accepted[int(slot)]
        shape = context_size(job["rows"]), job["width"]
        if x.shape != shape or y.shape != (shape[0],):
            raise ValueError("incorrect labeled support")
        kinds = levels > 0
        if (
            levels.shape != (shape[1],)
            or int(classes) != job["classes"]
            or int(kinds.sum()) != job["categories"]
        ):
            raise ValueError("incorrect support metadata")
        yield int(slot), x, y, kinds.tolist()


def archived(root, item):
    row, arm, selected, changed = item
    name = row["identity"] + ".npz"
    path = root / ("context-redraw-v2" if changed else "bank") / arm / "ready" / name
    if not changed and not path.exists():
        path = root / "trim" / arm / "ready" / name
    if row["sha256"] != selected["sha256"] or row["identity"] != selected["identity"]:
        raise ValueError("wrong archived presentation")
    values, labels, cats, k = observation.decode(observation.verified(path, row["sha256"]))
    x = values[: len(labels)]
    if (
        k != selected["classes"]
        or sum(cats) != selected["categorical"]
        or len(labels) != 3072
        or bool(np.isnan(x).any()) != bool(selected["support_missing"])
    ):
        raise ValueError("archived support mismatch")
    return x, labels, cats, k


def bank(root, item, support, slot):
    row, _, selected, _ = item
    x, labels, cats, k = archived(root, item)
    full = selected["quality"]
    saved = dict(
        both_useful=full["both_useful"],
        both_hard=full["both_hard"],
        simple=full["simple"],
        two_level=k == 0 and full["targets"] <= 2,
        imbalanced=k == 2 and selected["minority"] <= 612,
        **quality.features(x, cats),
        reduction=full["reduction"],
        undefined=None,
        check=None,
        null=None,
    )
    shortened = quality.measure(
        x, labels, k, cats, support=support, key=row["source_sha256"], slot=slot
    )
    return saved, shortened


def pairs(root, folder, trace, *, count=10000):
    receipt = json.loads((folder / "receipt.json").read_bytes())
    groups = folder / "groups.jsonl"
    if receipt != dict(tables=count, trace=contexts.digest(trace), groups=contexts.digest(groups)):
        raise ValueError("input trace or group manifest changed")
    series = soak.cycle(RECIPE, 2, 96)
    with TemporaryDirectory() as work:
        soak.audit(series, trace, Path(work))
    accepted, updates = {}, {}
    for r in soak.stream(trace):
        if r["section"] == "attempt" and r["status"] == "accepted":
            accepted[r["slot"]] = r
        if r["section"] == "update":
            updates[r["gid"]] = r
    archive = observation.reference(root, selected=True)
    pairs = quality.match(archive, accepted)
    seen = set()
    for i, record in enumerate(map(json.loads, groups.read_bytes().splitlines())):
        if i != record["gid"]:
            raise ValueError("nonconsecutive group")
        for slot, x, y, categories in samples(folder, record, updates.pop(i), accepted):
            if slot in seen:
                raise ValueError("repeated example")
            seen.add(slot)
            job = accepted[slot]
            k = job["classes"]
            original = pairs[slot]
            if original[2]["classes"] != k:
                raise ValueError("mismatched target type")
            yield slot, x, y, categories, job, original
    if updates or seen != set(accepted) or len(seen) != count:
        raise ValueError("missing samples")


def key(slot, address):
    return hashlib.sha256(f"signal-v1:{slot}:{address}".encode()).hexdigest()


def compare(root, folder, trace):
    for slot, x, y, categories, job, original in pairs(root, folder, trace):
        k = job["classes"]
        saved, matched = bank(root, original, len(y), slot)
        fresh = quality.measure(
            x, y, k, categories, support=len(y), key=key(slot, job["address"]), slot=slot
        )
        yield dict(
            slot=slot,
            arm=job.get("mask_group", job["group"]),
            source=original[1],
            archived_id=original[0]["identity"],
            address=job["address"],
            rows=job["rows"],
            classes=k,
            support=len(y),
            saved=saved,
            matched=matched,
            fresh=fresh,
        )


def stats(rows):
    parts = [r["undefined"] for r in rows]
    metrics = dict(
        tables=len(rows),
        useful=sum(r["both_useful"] for r in rows),
        hard=sum(r["both_hard"] for r in rows),
        simple=sum(r["simple"] for r in rows),
        two_level=sum(r["two_level"] for r in rows),
        imbalanced=sum(r["imbalanced"] for r in rows),
        missing=sum(r["missing"] for r in rows),
        typed=sum(r["categorical"] > 0 for r in rows),
        wide=sum(r["columns"] > 64 for r in rows),
        active_typed=sum(r["active_categories"] > 0 for r in rows),
        active_wide=sum(r["active"] > 64 for r in rows),
        physical_columns=sum(r["columns"] for r in rows),
        active_columns=sum(r["active"] for r in rows),
        varying_categories=sum(r["active_categories"] for r in rows),
        undefined_parts=None if None in parts else sum(parts),
    )
    for field in ("reduction", "check", "null"):
        values = [r[field] for r in rows if r[field] is not None]
        if field != "reduction" and None in parts:
            metrics.update({f"{field}_{v}": None for v in ("valid", "median", "positive")})
            continue
        metrics[field + "_valid"] = len(values)
        metrics[field + "_median"] = median(values) if values else None
        metrics[field + "_positive"] = sum(v > 0 for v in values)
    return metrics


def summarize(rows):
    cells = defaultdict(list)
    for r in rows:
        k, n = r["classes"], r["rows"]
        task = "regression" if not k else "binary" if k == 2 else "multiclass"
        height = (
            "128-256"
            if n <= 256
            else "257-512"
            if n <= 512
            else "513-1024"
            if n <= 1024
            else "1025-4096"
        )
        for section, key in (
            ("all", "all"),
            ("task", task),
            ("source", r["arm"]),
            ("height", height),
            ("height-task", height + "-" + task),
        ):
            for population in ("saved", "matched", "fresh"):
                cells[section, key, population].append(r[population])
    return [
        dict(section=section, stratum=key, population=pop, **stats(group))
        for (section, key, pop), group in sorted(cells.items())
    ]


def run(root, folder, trace, out):
    out.mkdir(exist_ok=False, parents=True)
    stream = out / "signal.jsonl"
    with stream.open("x") as f:
        for i, row in enumerate(compare(root, folder, trace), 1):
            print(json.dumps(row, allow_nan=False, sort_keys=True), file=f, flush=True)
            if i % 200 == 0 or i == 1:
                print(f"stage=signal matched_pairs={i}/10000", flush=True)
    summary = summarize(map(json.loads, stream.read_bytes().splitlines()))
    report._write(out, "signal", summary)
    report._write(
        out,
        "signal-receipt",
        [
            dict(
                trace=contexts.digest(trace),
                contexts=contexts.digest(folder / "groups.jsonl"),
                results=contexts.digest(stream),
                pairs=10000,
            )
        ],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "contexts", "trace", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    run(args.root, args.contexts, args.trace, args.out)
