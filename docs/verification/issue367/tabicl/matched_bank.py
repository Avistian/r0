"""Prepare immutable unmasked and missing-data variants using synthetic contexts alone."""

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import contrast_probes as contrast
import coverage_receipt as receipt
import matched_table as table
import walkthrough_inputs as inputs
import walkthrough_study as study
from mixture367 import blend_schedule as blend
from mixture367 import typed_schedule
from official_reference import no_network

ARMS = (*blend.SOURCES.values(), *blend.COMMON)
EXTRA = ("supplement", "rare")
AUGMENT = ("fresh", "history", "nine-wide")
MAX_MASK = 28


def exclusion(row):
    if row["classes"] != row["observed_classes"]:
        return "vocabulary"
    if not 2 <= row["features"]["width"] <= 192:
        return "width"
    if row["distinct"] < 1536 or row["window_min"] < 384:
        return "diversity"
    return None


def variant(key, percent):
    """Use one independent stable draw per physical table, with nested masking levels."""
    if type(percent) is not int or not 0 <= percent <= MAX_MASK:
        raise ValueError("unexpected corruption percentage")
    h = table.sha(b"mask-367-v1" + bytes.fromhex(key))
    if int(h[:8], 16) % 100 >= percent:
        return None
    mode = ("random", "conditional")[int(h[8], 16) % 2]
    rate = (0.004, 0.025, 0.10, 0.26)[int(h[9], 16) % 4]
    return (mode, rate, int(h[10:26], 16))


def agree(record, probe):
    if record["effective"] != probe["task"] or any(
        record[k] != probe[k] for k in typed_schedule.KEYS
    ):
        raise ValueError("different source or task")


def code():
    paths = [Path(m.__file__) for m in (contrast, receipt, table, inputs, study)]
    paths.extend((Path(__file__), Path(contrast.binary_signal.__file__)))
    return {p.name: table.sha(p.read_bytes()) for p in paths}


def catalog(root, pool, arm):
    """Bind the physical list and its existing measurements before creating any variants."""
    if arm in EXTRA:
        pattern = "rare-*-1" if arm == "rare" else "supp-*-1"
        paths = sorted((root / "supplement").glob(pattern))
        results = [(p, *receipt.intake(p)) for p in paths]
        if len(results) != 4:
            raise ValueError("expected four completed generation streams")
        inventory = {p.name: info["sha256"] for p, info, _ in results}
        rows = [(p, row, None) for p, _, group in results for row in group]
        rows.sort(key=lambda t: t[1]["request"]["slot"])
    else:
        folder, header, source = inputs.plan(root, pool, arm, 1, 0)
        raw = (root / f"walk-input-{arm}-0.jsonl").read_bytes()
        meta, *records = map(json.loads, raw.splitlines())
        if not raw.endswith(b"\n") or meta != header:
            raise ValueError("changed coverage observations")
        study.check_draw(records, source, set())
        inventory = {arm: table.sha(raw)}
        rows = [(folder, row, obs) for row, obs in zip(source, records, strict=True)]
    plan = dict(
        arm=arm,
        inputs=inventory,
        programs=code(),
        positions=contrast.ORIGINS,
        size=len(rows),
        diagnostic_only=True,
    )
    return plan, rows


def publish(folder, payload, key):
    path = folder / "ready" / (key + ".npz")
    if path.exists():
        if payload != path.read_bytes():
            raise ValueError("different existing transformed table")
        return
    with path.open("xb") as f:
        f.write(payload)


def candidate(folder, row, payload, obs, *, corruption=None):
    """Only materialize a table after checking labels, aliases and context diversity."""
    episode = table.decode(payload)
    rejection = table.reason(episode, masked=corruption is not None)
    if rejection:
        return {"rejected": rejection}
    view = episode.view
    item = dict(
        identity=episode.episode_id,
        source_sha256=row["source_sha256"],
        sha256=table.sha(payload),
        active=row["active"],
        task_type=view.task_type,
        classes=len(view.classes),
        vocabulary="declared",
    )
    publish(folder, payload, item["identity"])
    categories = sum(f.kind == "categorical" for f in view.features)
    if obs is None or corruption is not None:
        measured = inputs.measure(folder, item)
        probe = contrast.probe(folder, item, {})
        agree(measured, probe)
        if probe["categories"] != categories:
            raise ValueError("different categorical count")
        item["probe"] = probe
    else:
        # The unmasked feature values, missingness and labels were checked verbatim.
        measured = {**obs, **{k: item[k] for k in typed_schedule.KEYS}, "categorical": categories}
    if (
        exclusion(measured)
        or measured["classes"] != item["classes"]
        or measured["effective"] != item["task_type"]
        or measured["features"]["width"] != item["active"]
        or measured["categorical"] != categories
        or (corruption is not None and not measured["support_missing"])
    ):
        raise ValueError("unexpected measured support after transformation")
    return dict(item, observed=measured, corruption=corruption)


def prepare(folder, arm, entry, masks):
    location, row, obs = entry
    record = dict(original=row["identity"], raw=row["sha256"], key=row["source_sha256"])
    if arm == "fresh":
        record["slot"] = row["slot"]
    if arm in EXTRA:
        record["request"] = row["request"]["slot"]
    if obs is not None and (reason := exclusion(obs)):
        return dict(record, rejected=reason)
    raw = (location / "ready" / (row["identity"] + ".npz")).read_bytes()
    if table.sha(raw) != row["sha256"]:
        raise ValueError("unexpected original bytes")
    mask = masks.get(row["identity"])
    if arm in table.RECOVER:
        original = table.transform(raw, row, mask)
    else:
        if mask is not None:
            raise ValueError("unexpected original mask")
        original = raw
    base = candidate(folder, row, original, obs)
    if "rejected" in base:
        return dict(record, **base)
    record["base"] = base
    corruption = variant(record["key"], MAX_MASK)
    if arm in AUGMENT and corruption and not base["observed"]["support_missing"]:
        changed = table.transform(raw, row, mask, corruption=corruption)
        record["variant"] = candidate(folder, row, changed, obs, corruption=corruption)
    return record


def digest(folder, plan, records):
    reasons = Counter(r["rejected"] for r in records if "rejected" in r)
    variants = Counter(r["variant"].get("rejected", "ok") for r in records if "variant" in r)
    return dict(
        **plan,
        records=table.sha((folder / "items.jsonl").read_bytes()),
        eligible=len(records) - reasons.total(),
        rejected=reasons,
        variants=variants,
    )


def materialize(root, pool, arm, folder):
    started = time.monotonic()
    plan, entries = catalog(root, pool, arm)
    masks = contrast.origins(root)
    (folder / "ready").mkdir(exist_ok=True, parents=True)
    file = folder / "items.jsonl"
    if file.exists():
        raw = file.read_bytes()
        header, *records = map(json.loads, raw.splitlines())
        if (
            not raw.endswith(b"\n")
            or header != plan
            or len(records) > len(entries)
            or any(
                r["raw"] != entry[1]["sha256"] for r, entry in zip(records, entries, strict=False)
            )
        ):
            raise ValueError("unexpected partial measurements")
    else:
        file.write_text(json.dumps(plan, sort_keys=True) + "\n")
        records = []
    with file.open("a") as f:
        for entry in entries[len(records) :]:
            row = prepare(folder, arm, entry, masks)
            print(json.dumps(row, sort_keys=True, allow_nan=False), file=f, flush=True)
            records.append(row)
            i = len(records)
            if i % 100 == 0 or i in (1, len(entries)):
                elapsed = time.monotonic() - started
                print(f"arm={arm} checked={i}/{len(entries)} seconds={elapsed:.1f}", flush=True)
    result = digest(folder, plan, records)
    with (folder / "receipt.json").open("x") as f:
        print(json.dumps(result, sort_keys=True), file=f)
    print(result["eligible"], result["rejected"], result["variants"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--pool", type=Path, required=True)
    ap.add_argument("--arm", choices=ARMS, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    sys.addaudithook(no_network)
    materialize(args.root, args.pool, args.arm, args.out)
