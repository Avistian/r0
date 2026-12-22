"""Validate the exact retained regression example, counts and unmodified input receipt."""

import gzip
import json
import math

from graph_supply import demand, on_track

from . import budget
from .next_run import retain, targets


def retained(directory, records, files):
    batches = [r for r in records if not r["classification"]]
    if not batches or any(r["query_stats"] for r in records if r["classification"]):
        raise ValueError("missing or misplaced target diagnostics")
    top = max(batches, key=lambda x: x["query_stats"]["max_abs_z"])
    peak = top["query_stats"]["max_abs_z"]
    bounded = sum(r["query_stats"]["bounded_tables"] for r in batches)
    if bounded:
        if not {"tail.json", retain.FILE}.issubset(files):
            raise ValueError("missing original target")
        info = json.loads((directory / "tail.json").read_bytes())
        sample = retain.restore(directory, info)
        if (
            info["batch_sha256"] != top["input_sha256"]
            or info["max_abs_z"] != peak
            or sample.records[0]["address"] != top["query_stats"]["max_address"]
        ):
            raise ValueError("wrong original target")
    elif {"tail.json", retain.FILE}.intersection(files):
        raise ValueError("surplus target evidence")
    stats = [r["query_stats"] for r in batches]
    aggregate = {k: sum(r[k] for r in stats) for k in ("bounded_queries", "queries", "over_1k")}
    return dict(bounded_tables=bounded, max_abs_z=peak, **aggregate)


def segment(directory, packet, files, trace):
    """Match the current segment of the cumulative journal to the measured batches."""
    cursor = packet["cursor"]
    records = []
    with (
        gzip.open(directory / "events.jsonl.gz", "rt")
        if budget.main_packet(packet)
        else (directory / "events.jsonl").open()
    ) as stream:
        for line in stream:
            item = json.loads(line)
            if item["section"] == "update" and item["cursor"] > cursor:
                records.append(item)
    keys = ("input_sha256", "count", "classification", "addresses")
    if len(records) != len(trace):
        raise ValueError("unmatched target trace")
    for event, r in zip(records, trace, strict=True):
        cursor += r["count"]
        if (
            event["stage"] != packet["stage"]
            or event["cursor"] != cursor
            or any(event[k] != r[k] for k in keys)
        ):
            raise ValueError("unmatched target batch")
        if r["classification"]:
            continue
        q = event["query_stats"]
        size = r["count"]
        queries = size * (r["rows"] - demand.context_size(r["rows"]))
        if (
            q.get("version") != targets.VERSION
            or q["bound"] != targets.BOUND
            or q["queries"] != queries
            or q["tables"] != size
            or q["max_address"] not in r["addresses"]
            or not 0 <= q["over_1k"] <= q["bounded_tables"] <= q["over_10"] <= size
            or not 0 <= q["above_fp32"] <= q["bounded_queries"] <= queries
            or not q["bounded_tables"] <= q["bounded_queries"]
            or bool(q["bounded_tables"]) != (q["max_abs_z"] > targets.BOUND)
            or bool(q["bounded_queries"]) != bool(q["bounded_tables"])
            or not 0 <= q["bounded_zero_pinball"] <= targets.BOUND / 2
            or not 0 <= q["zero_pinball"] <= q["max_abs_z"] / 2 + 1e-8 < math.inf
        ):
            raise ValueError("inconsistent regression target measurement")
    if packet["cursor"] + packet["tables"] != cursor:
        raise ValueError("different target extent")
    matched = set()
    for name in ("tail.json", retain.FILE):
        key = directory.name + "/" + name
        saved = directory / name
        if key in files or saved.exists():
            if not saved.is_file() or files.get(key) != on_track.file_digest(saved):
                raise ValueError("changed target receipt")
            matched.add(name)
    return retained(directory, records, matched)
