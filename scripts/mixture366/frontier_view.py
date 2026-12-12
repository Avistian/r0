"""Render a self-contained offline explorer for the two verified comparison tables."""

import argparse
import csv
import json
from pathlib import Path

from confirm import digest


def build(folder, output):
    data = {}
    for k in (4, 6):
        path = folder / f"leaderboard-{k}.csv"
        manifest = json.loads((folder / f"manifest-{k}.json").read_bytes())
        if digest(path) != manifest["full"]:
            raise ValueError("leaderboard mismatch")
        with path.open() as f:
            data[k] = list(csv.reader(f))
    template = Path(__file__).with_suffix(".html").read_text()
    with output.open("x") as f:
        f.write(
            template.replace(
                "__DATA__", json.dumps(data, separators=(",", ":")).replace("<", "\\u003c")
            )
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    build(args.folder, args.output)
