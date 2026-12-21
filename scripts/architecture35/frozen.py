"""Prepare the two approved #367 schedules once, with a shared store of synthetic views."""

import argparse
import hashlib
import io
import json
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from r0.modules import model

from . import continuation

SCHEDULES = {
    36701: "571b5e466967da6105689186d2e1c39073e9853a69da45b2a0f6c7476bd8361f",
    36702: "a234f6328dabc848bc14a3d4674d37049aceccfefd4e8b5835ded1189a6f853e",
}
INDEX = "35d3d02d96e092df8e61f9416507edfd0e5d5e8ab702159a6a269fe12be4c778"
MANIFEST = "7716d29db4d4848cf49b87c9ff522b8d98cc1d8b8640fa62b51408c601b4e436"
CONTEXT, QUERIES, BATCH = 768, 256, 4
PACKING = model.LearnerConfig.a100(scale="small", max_features=512)


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def write(file, view, targets):
    """Serialize FP32 inputs, then support and loss-only labels. Class IDs 0..9 are exact."""
    packed = model.pack(view, PACKING, torch.device("cpu"))
    values = model.rank_values(packed)
    if view.classes:
        truth = torch.tensor([view.classes.index(str(v)) for v in targets], dtype=torch.float32)
    else:
        y = torch.tensor(targets, dtype=torch.float64)
        truth = ((y - packed.location) / packed.scale).float()
    entry = (file.tell() // 4, values.size(1), len(view.classes))
    flat = torch.cat((values.flatten(), packed.targets.flatten().float(), truth))
    if flat.numel() != values.size(0) * (values.size(1) + 1) or not flat.isfinite().all():
        raise ValueError("invalid prepared training inputs")
    file.write(flat.numpy().tobytes())
    return entry


def read(path, digest, device):
    if sys.byteorder != "little" or sha(path) != digest:
        raise ValueError("different rank cache digest or byte order")
    return torch.from_file(str(path), size=path.stat().st_size // 4, dtype=torch.float32).to(device)


def unpack(data, entry, context=CONTEXT, queries=QUERIES):
    start, width, classes = entry
    rows = context + queries
    end = start + width * rows
    values = data[start:end].view(1, rows, width)
    targets = data[end : end + rows].view(1, rows)
    if classes:
        targets = targets.long()
    return values, targets[:, :context], targets[:, context:]


def verify(folder, *, extend=False):
    manifest = folder / "cache.json"
    if sha(manifest) != (continuation.MANIFEST if extend else MANIFEST):
        raise ValueError("unapproved training manifest")
    meta = json.loads(manifest.read_text())
    index = continuation.INDEX if extend else INDEX
    schedules = continuation.SCHEDULES if extend else SCHEDULES
    if meta["index"] != index or meta["schedules"] != {str(k): v for k, v in schedules.items()}:
        raise ValueError("unapproved training schedules")
    if extend and (
        meta["data"] != continuation.DATA or len(meta["entries"]) != continuation.STEPS * BATCH
    ):
        raise ValueError("unexpected continuation payload")
    return meta


def ordered(meta, seed):
    return [meta["entries"][i] for i in meta["orders"][str(seed)]]


class Stream:
    """One-based random access makes segment boundaries independent of iteration state."""

    def __init__(self, folder, seed, device, *, extend=False):
        if seed not in SCHEDULES:
            raise ValueError("unapproved seed")
        meta = verify(folder, extend=extend)
        self.seed = seed
        self.entries = ordered(meta, seed)
        self.data = read(folder / "ranks.bin", meta["data"], device)

    def batch(self, step):
        if type(step) is not int or not 1 <= step <= len(self.entries) // BATCH:
            raise ValueError("outside the frozen schedule")
        return [unpack(self.data, e) for e in self.entries[BATCH * (step - 1) : BATCH * step]]


def permutation(records, requested):
    positions = {(row["identity"], row["window"]): i for i, row in enumerate(records)}
    order = [positions.get((row["identity"], row["window"]), -1) for row in requested]
    if sorted(order) != list(range(len(records))) or [records[i] for i in order] != requested:
        raise ValueError("different training identities, vocabulary or windows")
    return order


def schedules(pool):
    from mixture367 import mixture_schedule, modal_reference, training_windows, typed_remote

    if sha(pool / "index.json") != INDEX:
        raise ValueError("wrong synthetic index")
    orders = {}
    for letter, (seed, digest) in zip("ab", SCHEDULES.items(), strict=True):
        spec = modal_reference.spec(f"v2-search-repeat-{letter}")
        plan = mixture_schedule.manifest(pool, spec)
        if (
            spec["seed"] != seed
            or spec["batch"] != BATCH
            or {"observation", "target_policy"}.intersection(spec)
            or typed_remote.summary(plan, spec)["schedule_sha256"] != digest
        ):
            raise ValueError("unapproved #367 schedule")
        if not orders:
            sources = training_windows.sources(plan["training"], spec)
            layout = [dict(row, window=w) for row in sources for w in range(4)]
        orders[seed] = permutation(layout, plan["training"])
    return sources, orders


def encode(job):
    from mixture367 import tabicl_train, training_windows

    pool, record = job
    x, y = tabicl_train.sample(pool, record, 4 * CONTEXT, 4 * QUERIES)
    file = io.BytesIO()
    entries = [write(file, v, t) for v, t in training_windows.views(x, y, range(4))]
    return entries, file.getvalue()


def prepare(pool, out, *, workers=4):
    if not 1 <= workers <= 8 or sys.byteorder != "little":
        raise ValueError("expected 1..8 workers on a little endian host")
    torch.set_num_threads(1)
    sources, orders = schedules(pool)
    out.mkdir()
    data = out / "ranks.bin"
    entries = []
    with data.open("xb") as file, ProcessPoolExecutor(max_workers=workers) as executor:
        for i in range(0, len(sources), 100):
            for batch, payload in executor.map(encode, [(pool, r) for r in sources[i : i + 100]]):
                entries.extend((file.tell() // 4 + offset, f, k) for offset, f, k in batch)
                file.write(payload)
            print(f"stage=cache tables={i + 100} views={len(entries)}", flush=True)
    metadata = dict(
        index=INDEX, schedules=SCHEDULES, data=sha(data), entries=entries, orders=orders
    )
    manifest = out / "cache.json"
    manifest.write_text(json.dumps(metadata, sort_keys=True, separators=(",", ":")))
    print(f"stage=cache data_sha256={metadata['data']} manifest_sha256={sha(manifest)}")
    verify(out)


def prepare_archive(archive, out, *, workers=4):
    from mixture367 import typed_bundle

    pins = json.loads(
        (Path(__file__).parents[1] / "mixture367/search-repeat-pins.json").read_text()
    )
    if pins["index"] != INDEX:
        raise ValueError("unapproved archive index")
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        pool = Path(tmp) / "inputs"
        typed_bundle.stage(archive, pool, INDEX, pins["archive"])
        prepare(pool, out, workers=workers)
        (out / "archive.json").write_text(json.dumps(pins, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    prepare_archive(args.archive, args.out, workers=args.workers)
