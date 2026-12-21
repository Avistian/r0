"""Count repeated prepared tables in the frozen #35 inputs, independent of IDs."""

import argparse
import hashlib
import json
import struct
from pathlib import Path

import numpy as np

from . import frozen, monitors


def signatures(raw, width, classes):
    """Sort whole rows within the support and query sets. Keep feature order fixed."""
    rows = frozen.CONTEXT + frozen.QUERIES
    if width < 1 or len(raw) != 4 * (width + 1) * rows:
        raise ValueError("invalid prepared payload length")
    values = np.frombuffer(raw, dtype="<f4")
    if not np.isfinite(values).all():
        raise ValueError("nonfinite prepared payload")
    x = values[:-rows].reshape(rows, width)
    xy = np.column_stack((x, values[-rows:]))
    xy[xy == 0] = 0  # Canonicalize signed zeros.

    def digest(matrix, task):
        header = struct.pack("<4I", frozen.CONTEXT, frozen.QUERIES, width, task)
        h = hashlib.sha256(header)
        records = matrix.view(f"V{matrix.strides[0]}").ravel()
        h.update(np.sort(records[: frozen.CONTEXT]))
        h.update(np.sort(records[frozen.CONTEXT :]))
        return h.digest()

    return digest(xy, classes), digest(np.ascontiguousarray(xy[:, :-1]), 0)


def read(path, entries, expected):
    checksum = hashlib.sha256()
    result = []
    with path.open("rb") as stream:
        for index, (start, width, classes) in enumerate(entries, 1):
            if stream.tell() != 4 * start:
                raise ValueError("noncontiguous prepared views")
            raw = stream.read(4 * (frozen.CONTEXT + frozen.QUERIES) * (width + 1))
            checksum.update(raw)
            result.append(signatures(raw, width, classes))
            if index % 5000 == 0:
                print(f"stage=distinct checked={index}/{len(entries)}", flush=True)
        if stream.read(1) or checksum.hexdigest() != expected:
            raise ValueError("different prepared inputs")
    return result


def count(training, held):
    result = dict(training=len(training), monitors=len(held))
    for index, key in enumerate(("with_targets", "features_only")):
        inputs = {values[index] for values in training}
        others = {values[index] for values in held}
        result[key] = dict(
            unique=len(inputs),
            duplicates=len(training) - len(inputs),
            unique_monitors=len(others),
            overlap=len(others & inputs),
        )
    return result


def inspect(cache):
    meta = frozen.verify(cache)
    held = monitors.verify(cache)
    ordered = list(range(len(meta["entries"])))
    if len(ordered) != 40000 or any(sorted(v) != ordered for v in meta["orders"].values()):
        raise ValueError("expected every prepared training view once per seed")
    training = read(cache / "ranks.bin", meta["entries"], meta["data"])
    checks = read(cache / "monitor.bin", held, monitors.DATA)
    return count(training, checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--out", type=Path, help="fresh filename for the aggregate counts")
    args = parser.parse_args()
    summary = json.dumps(inspect(args.cache), indent=2, sort_keys=True)
    if args.out:
        with args.out.open("x") as file:
            file.write(summary + "\n")
    print(summary)
