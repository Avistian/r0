"""Reconstruct selected replacement inputs and audit all four windows before packing."""

import argparse
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

import matched_freeze as freeze
import matched_publish as publication
import matched_table as mt
import scale_draw as study
import scale_measure as measure
import scale_stock as stock
import torch
from mixture367 import typed_bundle, typed_schedule
from official_reference import no_network


def regression_jobs(pool, library, out, paths, pin, name, observations):
    block = None if name == "surplus" else Path(paths["block"])
    jobs = measure.candidates(pool, block, Path(paths["proof"]), pin["source"], out, library)
    found = {}
    for job, rec in zip(jobs, observations, strict=True):
        row = job[0]
        key = row["source_sha256"]
        if (
            row["address"] != rec["address"]
            or rec["arm"] != row["arm"]
            or key != rec["source"]
            or key in found
            or (block and name != f"{row['arm']}-{row['block']}")
            or ("base" in rec and key != rec["base"]["source_sha256"])
        ):
            raise ValueError("unmatched regression measurement")
        found[key] = (job, rec)
    return found


def input_jobs(inputs, locations, pool, library, out, pins):
    layout = json.loads(locations.read_bytes())
    if set(layout) != set(pins):
        raise ValueError("different source inventory")
    table = {}
    for name, pin in pins.items():
        paths = layout[name]
        raw = measure.reg.a.checked(inputs / f"{name}.jsonl", pin["measured"])
        head, *records = map(json.loads, raw.splitlines())
        if head["source"] != pin["source"] or head["code"] != measure.code():
            raise ValueError("unmatched measurement code or origin")
        if name.startswith("binary-"):
            base = Path(paths["binary"]).resolve()
            info, jobs = measure.intake(base, pin["source"])
            if info["pilot"] or info["parts"] != 3 or name != f"binary-{info['part']}":
                raise ValueError("unexpected binary inventory")
            found = {}
            for row, rec in zip(jobs, records, strict=True):
                key = row["source_sha256"]
                if row["request"]["slot"] != rec["address"] or any(
                    row[k] != rec["base"][k] for k in typed_schedule.KEYS
                ):
                    raise ValueError("unmatched binary source")
                found[key] = base / "ready" / (row["identity"] + ".npz")
        else:
            found = regression_jobs(pool, library, out, paths, pin, name, records)
        if table.keys() & found.keys():
            raise ValueError("overlapping additional sources")
        table.update(found)
        print(f"inventory={name} measured={len(found)}", flush=True)
    return table


def recover(job, record, info):
    """Repeat the category, constant-column and masking transforms on selected regressions."""
    item = record.get("base")
    if item is None or record.get("rejected") or info["original"] != job[0]["identity"]:
        raise ValueError("unexpected or rejected regression")
    data, reason, kept = measure.regression_bytes(*job)
    if (
        reason
        or list(kept) != list(info["kept"])
        or mt.sha(data) != item["sha256"]
        or mt.decode(data).episode_id != item["identity"]
    ):
        raise ValueError("unmatched transformed regression")
    if info["corruption"] is not None:
        row = dict(
            identity=item["identity"],
            sha256=item["sha256"],
            active=item["features"]["width"],
            task_type="regression",
            source_sha256=item["source_sha256"],
        )
        data = mt.transform(data, row, corruption=info["corruption"])
    return data


def install(root, out, row, info, supplements):
    obs = info["obs"]
    if any(row[k] != obs[k] for k in typed_schedule.KEYS):
        raise ValueError("unmatched selected bytes")
    rel = Path("ready") / (row["identity"] + ".npz")
    target = out / rel
    job = supplements.get(row["source_sha256"])
    if job is None:
        base = "trim" if info["kept"] else "bank"
        area = "context-redraw-v2" if info["corruption"] is not None else base
        publication.bind(root / area / info["arm"] / rel, target, row["sha256"])
    elif isinstance(job, Path):
        publication.bind(job, target, row["sha256"])
    else:
        data = recover(*job, info)
        typed_bundle.check_table(data, row["sha256"])
        with target.open("xb") as stream:
            stream.write(data)


def inspect(out, row, info):
    counts = publication.inspect(out, row)
    obs = info["obs"]
    if (
        counts["categories"] != obs["categorical"]
        or counts["windows"] != 4
        or counts["query_targets"] != 1024
        or counts["masked"] != int(obs["support_missing"] > 0)
    ):
        raise ValueError("different masked or categorical exposure")
    return counts


def validation(root, out, index, digest):
    source = root / "repeat/selected/search-repeat"
    held = typed_schedule.monitors(json.loads((source / "monitors.json").read_bytes()))
    _, names = typed_bundle.metadata(index, held, digest)
    for name, value in names.items():
        if not name.startswith("ready/"):
            (out / name).parent.mkdir(parents=True, exist_ok=True)
            publication.bind(source / name, out / name, value)
    freeze.write_new(out / "monitors.json", held)


def run(root, inputs, locations, pool, library, selection, digest, out, volume):
    torch.set_num_threads(1)
    seal = stock.read(selection / "decision.json", digest)
    if (
        seal["diagnostic_only"] is not True
        or seal["eligible"] is not True
        or seal["counts"]["new"]["violations"]
        or seal["original"] != stock.SELECTED
        or seal["batches"] != stock.read(inputs / "pins.json", seal["measured"])
    ):
        raise ValueError("unapproved replacement selection")
    index = stock.read(selection / "index.json", seal["index"])
    records = stock.read(selection / "observations.json", seal["observations"])
    original = stock.read(root / "repeat/selected/search-repeat/index.json", stock.SELECTED)
    excluded = {r[k] for r in original for k in typed_schedule.KEYS}
    study.design.blend.check(index, study.VERSION, excluded)
    jobs = input_jobs(inputs, locations, pool, library, out, seal["batches"])
    out.mkdir()
    (out / "ready").mkdir()
    validation(root, out, index, seal["index"])
    freeze.write_new(out / "index.json", index)
    checks = {}
    additional = Counter()
    for pos, (row, info) in enumerate(zip(index, records, strict=True), 1):
        if volume and shutil.disk_usage(volume).free < (2400 << 20):
            raise ValueError("insufficient free disk space")
        if row["source_sha256"] in jobs:
            additional[info["arm"]] += 1
        install(root, out, row, info, jobs)
        checks[publication.check_id(row)] = inspect(out, row, info)
        if pos == 1 or pos % 250 == 0:
            print(f"verified={pos}/10000", flush=True)
    actual, views, groups = publication.group_counts(index, checks)
    profile = seal["counts"]["new"]
    publication.check_totals(actual, profile)
    if actual["masked"] != profile["counts"]["missing"] or len(checks) != 10000:
        raise ValueError("unmatched exposure")
    audit = dict(
        diagnostic_only=True,
        selection=digest,
        paid=False,
        table_audits=freeze.digest(checks),
        columns=actual["features"],
        views=views,
        tasks=groups,
        additional=additional,
    )
    receipt = dict(
        diagnostic_only=True,
        split="synthetic training",
        program=dict(version=study.VERSION),
        index_sha256=seal["index"],
        validation_sha256=typed_schedule.MONITORS,
        seal=digest,
        accepted=actual,
        checks=freeze.digest(audit),
    )
    freeze.write_new(out / "audit.json", audit)
    freeze.write_new(out / "receipt.json", receipt)
    print("verified", freeze.digest(receipt), flush=True)


if __name__ == "__main__":
    sys.addaudithook(no_network)
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "inputs", "locations", "pool", "library", "selection", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--digest", required=True)
    parser.add_argument("--volume", type=Path, help="Backing volume to monitor for free space")
    run(**vars(parser.parse_args()))
