"""Independent label checks for the longer screen, which may train on all four windows."""

import argparse
import json
from pathlib import Path

from . import frozen

SOURCE = "bdeb41a4039d121cdc74b1d95c0bba641adb72d5a3bc191c18cf499c3265ed5e"
INDEX = "52b1d02bef2c389d75f42272f8d6654dd7a1c41a6cada5ae4d99cf6fd19e091a"
DATA = "49cb8652a00446711106bac146a589d31d329ac169bb4c0de9f01ba4d44d6018"
FILES = {"monitor.json": INDEX, "monitor.bin": DATA}
COUNTS = dict(binary=32, multiclass=32, regression=32)


def disjoint(training, held):
    fields = ("identity", "source_sha256", "sha256")
    used = {r[k] for r in training for k in fields}
    for key in fields:
        ids = {r[key] for r in held}
        if len(ids) != len(held):
            raise ValueError("duplicate synthetic monitor")
        if not ids.isdisjoint(used):
            raise ValueError("training and synthetic monitors overlap")


def verify(folder):
    for name, digest in FILES.items():
        path = folder / name
        if not path.is_file() or frozen.sha(path) != digest:
            raise ValueError("unapproved monitor inputs")
    return json.loads((folder / "monitor.json").read_text())


def prepare(pool, out):
    from mixture367 import tabicl_train

    if (
        frozen.sha(pool / "monitors.json") != SOURCE
        or frozen.sha(pool / "index.json") != frozen.INDEX
    ):
        raise ValueError("unexpected monitor or training index")
    rows = json.loads((pool / "monitors.json").read_text())["balanced_validation"]
    disjoint(json.loads((pool / "index.json").read_text()), rows)
    # The archived evaluation sampler checks table bytes, identity and the support/query split.
    with (out / "monitor.bin").open("xb") as stream:
        entries = [
            frozen.write(stream, *tabicl_train.sample(pool, row, frozen.CONTEXT, frozen.QUERIES))
            for row in rows
        ]
    with (out / "monitor.json").open("x") as stream:
        json.dump(entries, stream, separators=(",", ":"))
    verify(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pool", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    prepare(args.pool, args.out)
    print(f"stage=monitor verified=96 digest={DATA}")
