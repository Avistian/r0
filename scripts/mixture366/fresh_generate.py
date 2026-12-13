"""Generate the fresh paired CPU audit with pinned official seeds on Linux."""

import hashlib
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

from upstream import ARCHIVE, PIN, install, produce
from verify_split_profile import _generate

from r0.modules.generation import TrainingMixture


def run(root, source, workers):
    assert os.environ.get("PYTHONHASHSEED") == "0"
    install(source)
    plan = TrainingMixture("revised-split", core="official")
    assert plan.identity == "e1feb6564b924bcb94a39b8fa75eb656c872f22059505921deffab4a2fcb8d3f"
    with mp.get_context("fork").Pool(workers, maxtasksperchild=2500) as pool:
        for j in range(70, 86):
            start = time.monotonic()
            folder = root / str(j)
            dest = folder / "native"
            dest.mkdir(parents=True)
            requests = plan.inventory_requests(j)
            assert all((r.source, r.archive_sha256) == (PIN, ARCHIVE) for r in requests)
            addresses = pool.map(_generate, [(dest, r) for r in requests], chunksize=3)
            assert addresses == [r.address for r in requests]
            candidate = time.monotonic() - start
            first = 12000000 + (j - 70) * 4800
            refs = pool.map(produce, [(dest, i) for i in range(first, first + 4800)], chunksize=4)
            assert refs == list(range(first, first + 4800))
            files = [json.loads((dest / f"{i}.json").read_bytes()) for i in addresses + refs]
            rows = [r.get("sha256") for r in files]
            receipt = dict(
                block=j,
                first=first,
                workers=workers,
                source=PIN,
                archive=ARCHIVE,
                recipe=plan.identity,
                attempts=len(rows),
                errors=[r["index"] for r in files if "error" in r],
                candidate_s=candidate,
                total_s=time.monotonic() - start,
                source_hash=hashlib.sha256(json.dumps(rows).encode()).hexdigest(),
            )
            (folder / "receipt.tmp").write_text(json.dumps(receipt, indent=2))
            (folder / "receipt.tmp").rename(folder / "receipt.json")
            print(j, receipt["errors"], receipt["candidate_s"], receipt["total_s"], flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    run(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))
