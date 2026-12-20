"""Reconcile two completed CPU supply traces by group, slot and attempted addresses.

Run after each trace passes its own inventory and version checks. Includes
speculative work. No model or cloud. Inputs are never read from a network.
"""

import argparse
import csv
import gzip
import hashlib
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path


def require(ok, message):
    if not ok:
        raise ValueError(message)


def write(out, name, rows):
    with (out / (name + ".csv")).open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {k: format(v, ".12g") if isinstance(v, float) else v for k, v in row.items()}
            )


def identity(r):
    return r["address"], r.get("origin", r["address"]), r.get("part", 0)


def role(r):
    return r.get("balance", "other-typed") if r["group"] == "typed" else r["group"]


def bucket(r):
    return role(r), r["classes"], r["rows"], r["width"]


@dataclass(slots=True)
class Slot:
    key: tuple
    draw: tuple | None = None
    wall: float = 0.0
    cpu: float = 0.0
    refused: int = 0
    extra: int = 0
    screen: int = 0
    chain: bytes = b""


def apply(state, r):
    require(state.key == bucket(r), "changed request")
    require(all(math.isfinite(r[k]) and r[k] >= 0 for k in ("wall", "cpu")), "invalid cost")
    state.wall += r["wall"]
    state.cpu += r["cpu"]
    ok = r["status"] == "accepted"
    require(ok or r["status"] == "refused" and r["reason"], "unexplained refusal")
    if r["section"] == "extra-attempt":
        state.extra += 1
        return
    require(r["attempt"] == state.refused and state.draw is None, "out-of-order attempt")
    state.chain = hashlib.sha256(
        state.chain + json.dumps([*identity(r), r["status"], r.get("reason")]).encode()
    ).digest()
    if ok:
        state.draw = identity(r)
    else:
        state.refused += 1
        state.screen += int(r["reason"].startswith("screen_"))


def charged(r):
    ok = r["status"] == "accepted"
    extra = r["section"] == "extra-attempt"
    return dict(
        attempts=1,
        used=int(ok and not extra),
        refused=int(not ok),
        surplus=int(ok and extra),
        seconds=r["wall"],
        cpu=r["cpu"],
        used_cpu=r["cpu"] * (ok and not extra),
        refused_cpu=r["cpu"] * (not ok),
        oob_refused=int(r.get("oob") == "unpredictable"),
        oob_cpu=r["cpu"] * (r.get("oob") == "unpredictable"),
    )


def read(d):
    trace = d / "supply.jsonl.gz"
    with (d / "cpu-supply.csv").open() as f:
        summary = list(csv.DictReader(f))
    size = sum(int(row["tables"]) for row in summary)
    groups = sum(int(row["groups"]) for row in summary)
    require(size in (10000, 120000), "wrong sample size")
    outcomes = {}
    batches = {}
    equal = defaultdict(Counter)
    end = int(summary[0]["groups"])
    segment = 0
    digest = hashlib.sha256()
    delivered = set()
    with gzip.open(trace) as f:
        for r in map(json.loads, f):
            section = r["section"]
            if section in ("snapshot", "grant"):
                continue
            gid = r["gid"]
            if section == "update":
                require(
                    gid not in batches
                    and 0 <= gid < groups
                    and len(batches) < end
                    and (end - int(summary[segment]["groups"])) <= gid < end,
                    "bad group or window",
                )
                require(len(set(r["slots"])) == len(r["slots"]), "duplicate slot")
                for slot, address in zip(r["slots"], r["addresses"], strict=True):
                    key = gid, slot
                    require(
                        key not in delivered and outcomes[key].draw[0] == address,
                        "mismatched delivery",
                    )
                    delivered.add(key)
                batches[gid] = r["input_sha256"]
                digest.update(bytes.fromhex(r["input_sha256"]))
                if len(batches) == end:
                    require(
                        digest.hexdigest() == summary[segment]["delivered_sha256"],
                        "wrong batch hash",
                    )
                    segment += 1
                    if segment < len(summary):
                        end += int(summary[segment]["groups"])
                        digest = hashlib.sha256()
                continue
            require(section in ("attempt", "extra-attempt"), "unknown section")
            key = gid, r["slot"]
            if key not in outcomes:
                outcomes[key] = Slot(bucket(r))
            apply(outcomes[key], r)
            if r["group"] == "equal":
                equal[r["family"]].update(charged(r))
    require(
        segment == len(summary) and len(delivered) == size and delivered == outcomes.keys(),
        "incomplete delivery",
    )
    for field, name in (("refused", "refused"), ("extra", "extra_accepted+extra_refused")):
        expect = sum(int(r[col]) for col in name.split("+") for r in summary)
        require(expect == sum(getattr(t, field) for t in outcomes.values()), "mismatched " + field)
    require(
        math.isclose(
            sum(float(r["worker_s"]) for r in summary),
            math.fsum(t.wall for t in outcomes.values()),
            rel_tol=1e-8,
        ),
        "mismatched measured service",
    )
    require(
        sum(r["used"] for r in equal.values()) == sum(int(r["equal"]) for r in summary),
        "wrong family totals",
    )
    return outcomes, batches, equal


def compare(before, after):
    a, b0, equal0 = before
    b, b1, equal1 = after
    require(a.keys() == b.keys() and b0.keys() == b1.keys(), "not the same positions")
    total = defaultdict(Counter)
    different = set()
    for key, p in a.items():
        q = b[key]
        require(p.key == q.key, "changed assignment")
        if p.draw != q.draw:
            different.add(key[0])
        same = p.chain == q.chain
        for group in ("all", p.key[0]):
            total[group].update(
                dict(
                    tables=1,
                    same_draw=p.draw == q.draw,
                    same_chain=same,
                    original_refusals=p.refused,
                    screened_refusals=q.refused,
                    screen_flags=q.screen,
                    original_extras=p.extra,
                    screened_extras=q.extra,
                    original_wall=p.wall,
                    screened_wall=q.wall,
                    original_cpu=p.cpu,
                    screened_cpu=q.cpu,
                    fixed_original_cpu=same * p.cpu,
                    fixed_screened_cpu=same * q.cpu,
                    fixed_original_wall=same * p.wall,
                    fixed_screened_wall=same * q.wall,
                )
            )
    same_digest = {gid for gid, v in b0.items() if v == b1[gid]}
    matching = b0.keys() - different
    checks = [
        dict(
            groups=len(b0),
            same_digest=len(same_digest),
            same_draws=len(matching),
            changed_digest_same_draws=len(matching - same_digest),
            identical_digest_changed_draws=len(same_digest - matching),
        )
    ]
    families = []
    for arm, table in (("control", equal0), ("screened", equal1)):
        for name, stats in sorted(table.items()):
            families.append(dict(population=arm, family=name, **stats))
    return [dict(group=name, **stats) for name, stats in sorted(total.items())], checks, families


def run(control, screened, out):
    summaries, checks, families = compare(read(control), read(screened))
    out.mkdir(exist_ok=False)
    write(out, "proposal-cost", summaries)
    write(out, "group-overlap", checks)
    for arm in ("control", "screened"):
        write(out, arm + "-families", [r for r in families if r["population"] == arm])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("control", "screened", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    run(**vars(parser.parse_args()))
