"""Compare all retained Equal-weight proposals, including speculative work."""

import argparse
import hashlib
import json
import struct
from collections import defaultdict
from pathlib import Path

from graph_supply import graph, measure, plan

from graph_supply_audit import report


def cases(events):
    by_id = {}
    for r in events:
        if r["section"] not in ("attempt", "extra-attempt") or r["group"] != "equal":
            continue
        if r["address"] in by_id:
            raise ValueError("duplicate Equal-weight address")
        by_id[r["address"]] = (r["family"], r["address"], r["rows"], r["width"], r["classes"])
    for key in sorted(by_id, key=lambda a: (by_id[a][0] not in ("graph/quad", "analytic/gp"), a)):
        yield by_id[key]


def draw(case):
    name, address, n, f, k = case
    x, r = plan.produce(plan.Job(0, "equal", k, n, address), width=f)
    if name != r["family"]:
        raise ValueError("proposal family changed")
    digest = None
    if x is not None:
        h = hashlib.sha256()
        for a in (x.values, x.support, x.labels):
            h.update(a.tobytes())
        h.update(struct.pack("!dd", x.location, x.scale))
        digest = h.hexdigest()
    return dict(
        disposition=r.get("reason", r["status"]),
        digest=digest,
        pvalue=r.get("pvalue"),
        active=r.get("active"),
        min_class=r.get("min_class"),
        cpu=r["cpu"],
    )


def compare(source, files, out):
    with source.open() as stream:
        tasks = list(cases(map(json.loads, stream)))
    pairs = []
    for path in files:
        with path.open() as stream:
            rows = list(map(json.loads, stream))
        lookup = {tuple(r["case"]): r for r in rows}
        if len(lookup) != len(rows) or set(lookup) != set(tasks):
            raise ValueError("missing or duplicate cases")
        pairs.append(lookup)
    fields = ("disposition", "digest", "pvalue", "active", "min_class")
    groups = defaultdict(list)
    for t in tasks:
        a, b = (data[t] for data in pairs)
        groups[t[0]].append((a, b))
    results = []
    for family, both in sorted(groups.items()):
        valid = [(a, b) for a, b in both if a["status"] == b["status"] == "ok"]
        results.append(
            dict(
                family=family,
                attempts=len(both),
                errors=len(both) - len(valid),
                differences=sum(any(a[k] != b[k] for k in fields) for a, b in valid),
                reference_accepted=sum(a["digest"] is not None for a, b in valid),
                candidate_accepted=sum(b["digest"] is not None for a, b in valid),
                reference_cpu_s=sum(a["cpu"] for a, b in valid),
                candidate_cpu_s=sum(b["cpu"] for a, b in valid),
            )
        )
    out.mkdir(exist_ok=False, parents=True)
    report._write(out, "equal-control", results)
    report._write(
        out,
        "equal-control-files",
        [
            dict(file=p.name, sha256=hashlib.sha256(p.read_bytes()).hexdigest())
            for p in (source, *files)
        ],
    )
    return results and all(not (r["errors"] or r["differences"]) for r in results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--upstream", type=Path)
    p.add_argument("--compare", type=Path, nargs=2)
    p.add_argument("--out", type=Path)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    if args.compare:
        if not args.out:
            p.error("supply the comparison output folder")
        raise SystemExit(0 if compare(args.source, args.compare, args.out) else 1)
    if not args.upstream:
        p.error("supply upstream for CPU generation")
    graph.install(args.upstream)
    with args.source.open() as f:
        inputs = list(cases(map(json.loads, f)))
    for case, r in measure.isolate(draw, inputs, workers=args.workers, memory=1750, timeout=420):
        print(json.dumps(dict(case=case, **r), allow_nan=False), flush=True)
