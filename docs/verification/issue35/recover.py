"""Recover exactly the requested #367 payloads, including pruned S1 scratch data."""

import json
import tempfile
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from zipfile import ZipFile

import contrast_probes
import matched_table as mt
import matched_trim as trim
import numpy as np
import pilot_recipe as p

from r0.modules import delivery

PROOFS = {
    "native": "a1ae1dfbd60f3812d738ec954fac41e7da85cc385a61e72df69372f3868a3736",
    "history": "79db73426e7f1ab84ffc3eb829df0441017c3d24541ce0676d6f109ecd32868a",
    "nine-wide": "917726d68cb5f9f2064bb0a7fb3c4f53d72f22c2c7ea820ea8f55ed325ab60a8",
    "equal-weight": "26571c7253c24ee7b2f213e816f846668e0905d4892ecbe23ef6b277eb39665c",
}


def original(arm, row):
    row = dict(row)
    n = row["address"]
    with tempfile.TemporaryDirectory() as work:
        folder = Path(work)
        if arm == "equal-weight":
            result = p.CONTROL.draw(n)
        else:
            p.upstream.produce((folder, n, 4096, 3072), widths=(row["width"],) * 4)
            with np.load(folder / f"{n}.npz", allow_pickle=False) as data:
                x, y = data["x"], data["y"]
            if mt.sha(x.tobytes() + y.tobytes()) != row["source_sha256"]:
                raise ValueError("unmatched source inputs")
            result = p.render(arm, row, x, y)
        if result.identity != row["identity"]:
            raise ValueError("unmatched table")
        target = folder / "regenerated.npz"
        delivery.write_episode(
            target, result.episode(), available_bytes=32 << 20, version="compact-episode-v1"
        )
        payload = target.read_bytes()
    if mt.sha(payload) != row["sha256"]:
        raise ValueError("different original bytes")
    return payload


def regenerate(job):
    source, row, mask, out = job
    arm = source.arm
    if (source.original, source.obs["source_sha256"]) != (row["identity"], row["source_sha256"]):
        raise ValueError("unmatched S1 request")
    payload = original(arm, row)
    if arm in mt.RECOVER:
        payload = mt.transform(payload, dict(row, arm=arm, effective=source.obs["effective"]), mask)
    if source.kept:
        payload, kept = trim.drop(payload)
        if tuple(kept) != source.kept:
            raise ValueError("different constant map")
    if source.corruption:
        raise ValueError("masked example needs stored variant")
    save(out, source, payload)
    return arm


def save(out, item, data):
    if mt.sha(data) != item.obs["sha256"]:
        raise ValueError(f"{item.arm} payload does not match the corrected digest")
    with out.open("xb") as file:
        file.write(data)


def inventory(root, s1):
    masks = contrast_probes.origins(root)
    rows = {}
    for arm, seal in PROOFS.items():
        raw = (s1 / arm / "pool" / "selection.jsonl").read_bytes()
        if mt.sha(raw) != seal:
            raise ValueError("unexpected S1 selection ledger")
        rows[arm] = {
            r["identity"]: r for r in map(json.loads, raw.splitlines()) if r.get("slot") is not None
        }
    return masks, rows


def collect(root, folder, sources):
    """Reuse a stored view only after checking against its selected SHA-256."""
    ready = folder / "ready"
    ready.mkdir(exist_ok=True)
    physical = {}
    for path in [
        *root.glob("*/*/ready/*.npz"),
        *(root / "supplement").rglob("ready/*.npz"),
        *folder.glob("binary-*/ready/*.npz"),
    ]:
        physical[path.stem] = path
    remaining = []
    with ExitStack() as stack:
        zips = {}
        for title in ("search", "pair", "blend", "more", "typed"):
            z = stack.enter_context(ZipFile(root / (title + "-10000.zip")))
            zips.update(dict.fromkeys(z.namelist(), z))
        for item in sources:
            out = ready / (item.identity + ".npz")
            key = "ready/" + out.name
            if out.exists():
                if mt.sha(out.read_bytes()) != item.obs["sha256"]:
                    raise ValueError("changed cached source")
            elif item.identity in physical:
                save(out, item, physical[item.identity].read_bytes())
            elif key in zips:
                save(out, item, zips[key].read(key))
            elif item.arm in PROOFS:
                remaining.append(item)
            else:
                raise ValueError(f"unavailable source {item.arm} {item.identity}")
    return remaining


def recover(root, folder, s1, upstream, sources, workers):
    if not 1 <= workers <= 8 or len({i.key for i in sources}) != len(sources):
        raise ValueError("invalid recovery jobs")
    remaining = collect(root, folder, sources)
    print(f"selected={len(sources)} regenerate={len(remaining)}", flush=True)
    if not remaining:
        return
    masks, rows = inventory(root, s1)
    jobs = [
        (
            r,
            rows[r.arm][r.original],
            masks.get(r.original),
            folder / "ready" / (r.identity + ".npz"),
        )
        for r in remaining
    ]
    with ProcessPoolExecutor(
        max_workers=workers, initializer=p.upstream.install, initargs=(upstream.resolve(),)
    ) as executor:
        for i, _ in enumerate(executor.map(regenerate, jobs), 1):
            if i % 25 == 0 or i == len(remaining):
                print(f"recovered={i}/{len(remaining)}", flush=True)
