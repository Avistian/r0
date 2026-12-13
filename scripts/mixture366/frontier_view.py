"""Render a self-contained offline explorer for the two verified comparison tables."""

import argparse
import base64
import csv
import gzip
import json
from pathlib import Path

from confirm import digest


def build(folder, output, shortlist=None):
    data = {}
    for k in (4, 6):
        path = folder / f"leaderboard-{k}.csv"
        manifest = json.loads((folder / f"manifest-{k}.json").read_bytes())
        if digest(path) != manifest["full"]:
            raise ValueError("leaderboard mismatch")
        with path.open() as f:
            data[k] = list(csv.reader(f))
    picks = {}
    if shortlist:
        from breadth_frontier import label

        plans = json.loads(shortlist.read_bytes())["plans"]
        picks = {
            k: label(tuple(p["classification"]), tuple(p["regression"])) for k, p in plans.items()
        }
        for table in data.values():
            if not set(picks.values()) <= {r[0] for r in table}:
                raise ValueError("unmatched shortlist")
    payload = json.dumps(data, separators=(",", ":")).replace("<", r"\u003c")
    if len(payload) > 12_000_000:
        payload = json.dumps(
            base64.b64encode(gzip.compress(payload.encode(), compresslevel=3, mtime=0)).decode()
        )
    template = Path(__file__).with_suffix(".html").read_text()
    with output.open("x") as f:
        f.write(
            template.replace("__DATA__", payload).replace(
                "__PICKS__", json.dumps(picks).replace("<", r"\u003c")
            )
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--shortlist", type=Path)
    args = p.parse_args()
    build(args.folder, args.output, args.shortlist)
