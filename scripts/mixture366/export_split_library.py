"""Export only the synthetic ranking panels pinned by the revised-split policy."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from r0.modules.generation.lib.split_ranking import LIBRARY_SHA256

LOCK = (
    Path(__file__).resolve().parents[2]
    / "docs/verification/issue366/search/strata/reduced-lock.json"
)
PIN = "037d2309a974b92a810a258d5e4b4c46df8db234703420ec949902845d6522c4"
CONTENT = "c94949a11d98e72bdc1c481deb3e5d938497172ae27aec9662f2b293689aee63"
KEYS = ("width", "rank", "categorical", "unique", "missing", "tail", "skew", "corr")


def export(root: Path, numeric: Path, out: Path) -> None:
    raw = LOCK.read_bytes()
    if hashlib.sha256(raw).hexdigest() != PIN:
        raise ValueError("unrecognized synthetic history")
    policy = json.loads(raw)
    seen = set()
    chunks = []
    content = hashlib.sha256()
    # The lock records first encounter during cross-fitting, which puts block 0 last.
    # The frozen full ranking uses chronological order (four old and 24 newer seeds).
    for group, folder in (("reference", numeric), ("extended", root)):
        for name in sorted(policy[group], key=lambda item: int(item.split("/")[-2])):
            data = (folder / name).read_bytes()
            rows = list(map(json.loads, data.splitlines()))
            # Regeneration changes profiling telemetry. Pin every other field in row order.
            for row in rows:
                for key in ("seconds", "postprocess_s", "rss_kib", "audit_rss_kib"):
                    del row[key]
                payload = json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False)
                content.update(payload.encode() + b"\n")
            hashes = {bytes.fromhex(r["sha256"]) for r in rows}
            if len(rows) != 1200 or len(hashes) != 1200 or seen.intersection(hashes):
                raise ValueError("incorrect or reused synthetic bank")
            seen.update(hashes)
            for task in ("classification", "regression"):
                x = np.asarray(
                    [
                        [r["features"][k] for k in KEYS]
                        for r in rows
                        if r["accepted"] and r["task"] == task
                    ],
                    dtype="<f8",
                )
                if len(x) < 4 or not np.isfinite(x).all():
                    raise ValueError("invalid ranking panel")
                chunks.extend((len(x).to_bytes(4, "little"), x.tobytes()))
    if content.hexdigest() != CONTENT:
        raise ValueError("changed synthetic history")
    encoded = b"".join(sorted(seen)) + b"".join(chunks)
    sha = hashlib.sha256(encoded).hexdigest()
    if sha != LIBRARY_SHA256:
        raise ValueError("ranking library does not match the public recipe")
    with out.open("xb") as stream:
        stream.write(encoded)
    print(len(seen), len(chunks) // 2, len(encoded), sha)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "numeric", "out"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    export(args.root, args.numeric, args.out)
