"""Replay the first qualified 40k #367 window through the real screened workers."""

import argparse
import gzip
import hashlib
import json
from dataclasses import replace
from pathlib import Path

from graph_supply import curriculum, graph, relay
from graph_supply_audit import report, screened, soak


def extract(trace, out):
    # The receipt covers the stream up to the last update of this window.
    # Retain late speculative attempts and their assigned grants as well.
    stamp = hashlib.sha256()
    gids = set()
    with gzip.open(trace, "rb") as stream, gzip.open(out, "xt", compresslevel=1) as subset:
        for line in stream:
            if len(gids) < 305:
                stamp.update(line)
            row = json.loads(line)
            if row["section"] == "grant":
                if row.pop("segment") != 0:
                    continue
            elif row.get("gid", 305) >= 305:
                continue
            elif row["section"] == "update":
                gids.add(row["gid"])
            print(json.dumps(row, separators=(",", ":"), allow_nan=False), file=subset)
    if (
        gids != set(range(305))
        or stamp.hexdigest() != "3c06c8e27bbbbefe66c90235b65a1594429c4070c520db5ae187305cc9acca30"
    ):
        raise ValueError("unrecognized historical window")
    return stamp.hexdigest()


def run(trace, upstream, out):
    graph.install(upstream)
    out.mkdir(exist_ok=False, parents=True)
    original = out / "first.jsonl.gz"
    stamp = extract(trace, original)
    layout = curriculum.Layout((49_057_200, 822_400, 120_400), 3670001)
    window = layout.at(0)
    opts = dict(recipe="C128M6", screened=True, measured=True, balanced=True)
    case = window.case(**opts)
    series = relay.Series([replace(case, workers=5, pages=96)])
    key = window.identity(series.groups, **opts)
    replayed = out / "supply.jsonl.gz"
    soak.supply(series, replayed, original=original)
    match = soak.compare(original, replayed)
    screened.audit(series, replayed, out)
    if match["tables"] != 40000 or match["batches"] != 305:
        raise ValueError("missing inputs")
    report._write(out, "support-replay", [dict(prefix=stamp, planned_sha256=key, **match)])
    print(match, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("trace", "upstream", "out"):
        p.add_argument(name, type=Path)
    run(**vars(p.parse_args()))
