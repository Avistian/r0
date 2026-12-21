"""Build the extension cache locally and verify content against the first 40,000 views."""

import argparse
import hashlib
import io
import json
import shutil
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import extension_draw as draw
import extension_regression as regression
import matched_freeze as freeze
import numpy as np
import overlap
import recover
import torch
from architecture35 import distinct, frozen, monitors
from graph_supply import fixed_probe
from mixture367 import tabicl_train, training_windows
from official_reference import no_network


def encode(job):
    pool, record = job
    row = record.copy()
    offset = row.pop("offset")
    x, y = tabicl_train.sample(pool, row, 3072, 1024)
    if len(set(x.row_ids)) != 4096 or offset not in (0, 2):
        raise ValueError("unexpected row identifiers or window")
    file = io.BytesIO()
    entries, seen = [], set()
    for view, targets in training_windows.views(x, y, (offset, offset + 1)):
        entries.append(frozen.write(file, view, targets))
        if view.context_count != 768 or len(targets) != 256 or seen.intersection(view.row_ids):
            raise ValueError("training windows overlap")
        seen.update(view.row_ids)
    # Return row indices rather than raw IDs to keep the inter-process payload small.
    mask = np.packbits([i in seen for i in x.row_ids]).tobytes()
    return entries, file.getvalue(), int.from_bytes(mask, "little")


def check_rows(masks, record, used):
    key = record["source_sha256"]
    if not 0 < used < 1 << 4096 or used.bit_count() != 2048 or masks.get(key, 0) & used:
        raise ValueError("repeated context or query rows across training views")
    masks[key] = masks.get(key, 0) | used


def prepare(folder, records, orders, summary, out, workers):
    if not 1 <= workers <= 8 or sys.byteorder != "little":
        raise ValueError("need 1..8 workers on a little endian host")
    out.mkdir()
    data = out / "ranks.bin"
    masks, entries = {}, []
    with data.open("xb") as file, ProcessPoolExecutor(max_workers=workers) as pool:
        for i in range(0, len(records), 100):
            batch = records[i : i + 100]
            jobs = pool.map(encode, [(folder, row) for row in batch])
            for row, (views, payload, used) in zip(batch, jobs, strict=True):
                check_rows(masks, row, used)
                entries.extend((file.tell() // 4 + offset, f, k) for offset, f, k in views)
                file.write(payload)
            if i % 500 == 400:
                print(f"stage=cache slots={i + len(batch)} views={len(entries)}", flush=True)
    counts = Counter(v.bit_count() for v in masks.values())
    expected = {10000: {2048: 10000}, 5014: {4096: 4986, 2048: 28}}[summary["selected"]]
    if counts != expected or len(entries) != 20000:
        raise ValueError("different source counts or row coverage")
    meta = dict(
        index=summary["index"],
        schedules=summary["schedules"],
        data=frozen.sha(data),
        entries=entries,
        orders=orders,
    )
    freeze.write_new(out / "cache.json", meta)
    return dict(
        manifest=frozen.sha(out / "cache.json"),
        data=meta["data"],
        bytes=data.stat().st_size,
        used_rows=counts,
        columns=sum(row[1] for row in entries),
        widths=np.percentile([row[1] for row in entries], [0, 25, 50, 75, 100]).tolist(),
    )


def content(path, entries, digest):
    keys = [set(), set(), set()]
    counts = Counter()
    h = hashlib.sha256()
    with path.open("rb") as file:
        for offset, width, classes in entries:
            if file.tell() != offset * 4:
                raise ValueError("invalid view offset")
            raw = file.read(4096 * (width + 1))
            h.update(raw)
            full, inputs = distinct.signatures(raw, width, classes)
            x = np.frombuffer(raw, "<f4", count=1024 * width).reshape(1024, width).copy()
            x[x == 0] = 0
            keys[0].add(full)
            keys[1].add(inputs)
            keys[2].add(overlap.key(x))
            matches = int(overlap.matches(x).sum())
            counts.update(views=1, queries=256, matches=matches, all_match=int(matches == 256))
            if counts["views"] % 5000 == 0:
                print(f"stage=content checked={counts['views']}/{len(entries)}", flush=True)
        if file.read(1) or h.hexdigest() != digest or any(len(k) != len(entries) for k in keys):
            raise ValueError("changed or duplicate training or monitor examples")
    print(f"stage=content checked={len(entries)}", flush=True)
    return keys, counts


def check_probes(previous, batches):
    """The height-independent feature check drops labels, split and row and column order."""
    seen = set()
    for _, _, inputs, _ in batches:
        for table in inputs:
            x = table.numpy().copy()
            x[x == 0] = 0
            signature = overlap.key(x)
            if signature in seen or any(signature in values for values in previous):
                raise ValueError("fixed synthetic probe overlaps an existing input")
            seen.add(signature)
    if len(seen) != 256:
        raise ValueError("incomplete synthetic probe")
    return dict(unique=len(seen), panel=fixed_probe.SEAL)


def audit(old, out, sealed):
    before = frozen.verify(old)
    monitor = monitors.verify(old)
    if frozen.sha(out / "cache.json") != sealed["manifest"]:
        raise ValueError("different extension manifest")
    after = json.loads((out / "cache.json").read_bytes())
    if after["data"] != sealed["data"]:
        raise ValueError("different data digest")
    sets = []
    result = {}
    for key, path, entries, digest in (
        ("parent", old / "ranks.bin", before["entries"], before["data"]),
        ("validation", old / "monitor.bin", monitor, monitors.DATA),
        ("new", out / "ranks.bin", after["entries"], after["data"]),
    ):
        signatures, counts = content(path, entries, digest)
        if any(
            not a.isdisjoint(b)
            for earlier in sets
            for a, b in zip(earlier, signatures, strict=True)
        ):
            raise ValueError("overlap with earlier examples")
        sets.append(signatures)
        result[key] = dict(counts, unique=list(map(len, signatures)))
    result["fixed_probe"] = check_probes([part[2] for part in sets], fixed_probe.prepare())
    return result


def build(args):
    chosen, records, orders, summary, locations = draw.draw(
        args.identity, args.folder, args.historical, args.pool, args.regression
    )
    regression.restore(
        args.regression, args.folder, args.s1, args.upstream, chosen, locations, args.workers
    )
    recover.recover(args.identity, args.folder, args.s1, args.upstream, chosen, args.workers)
    out = args.folder / "prepared"
    summary.update(prepare(args.folder, records, orders, summary, out, args.workers))
    freeze.write_new(args.folder / "slots.json", records)
    for name in monitors.FILES:
        shutil.copyfile(args.parent / name, out / name)
    monitors.verify(out)
    summary["content"] = audit(args.parent, out, summary)
    freeze.write_new(args.folder / "draw.json", summary)
    print("verified", freeze.digest(summary), summary["manifest"], flush=True)


if __name__ == "__main__":
    sys.addaudithook(no_network)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "identity",
        "folder",
        "historical",
        "pool",
        "s1",
        "upstream",
        "parent",
        "regression",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    build(parser.parse_args())
