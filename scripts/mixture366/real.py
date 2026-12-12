"""Offline-only feature audit of nine named CC18 cache entries. No model selection."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from measure import descriptors
from scipy.io import arff

PANEL = (1590, 1461, 37, 31, 1489, 40701, 40975, 1067, 1464)


def read(root, key):
    with gzip.open(root / f"api/v1/json/data/{key}.gz") as f:
        d = json.load(f)["data_set_description"]
    if str(key) != d["id"] or "OpenML-CC18" not in d["tag"]:
        raise ValueError("unexpected data set")
    file = root / "data/v1/download" / d["file_id"] / f"{d['name']}.arff.gz"
    with gzip.open(file, "rt") as f:
        values, meta = arff.loadarff(f)
    names = meta.names()
    names.remove(d["default_target_attribute"])
    idx = np.random.default_rng([366, key]).choice(len(values), 614, replace=False)
    cols = []
    for name in names:
        col = values[name][idx]
        if col.dtype.kind == "S":
            codes = np.unique(col, return_inverse=True)[1]
            col = np.where(col == b"?", np.nan, codes)
        cols.append(col)
    return descriptors(np.column_stack(cols), 614)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    print(json.dumps({key: read(args.cache, key) for key in PANEL}, allow_nan=False))
