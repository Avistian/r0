"""Reconstruct the committed timing tables from the local CPU packet directories."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from . import delivery, families, profile, receipt


def refusals(events):
    counts = Counter()
    for r in events:
        k = r["section"]
        if k not in ("attempt", "proposal", "replay", "matrix", "equal", "parity", "scheduled"):
            continue
        p = r.get("proposal", r)
        reason = p.get("reason")
        status = p["status"]
        if status == "ok":
            if k == "equal" and p["outcome"] != "accepted":
                status, reason = "screened", p["outcome"]
            elif k in ("parity", "scheduled") and not p["passed"]:
                reason = p.get("before_refused") or p.get("after_refused") or p.get("filter_error")
                status = (
                    "both_refused"
                    if p.get("before_refused") and p.get("after_refused")
                    else "unresolved"
                )
            else:
                continue
        if status == "accepted":
            continue
        counts[r.get("trial", k), r["rows"], status, reason or status] += 1
    return [
        dict(section=k, rows=n, status=s, reason=reason, count=count)
        for (k, n, s, reason), count in sorted(counts.items())
    ]


def _write(out, name, rows):
    if not rows:
        raise ValueError(f"no records for {name}")
    with (out / (name + ".csv")).open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {k: format(v, ".10g") if isinstance(v, float) else v for k, v in row.items()}
            )


def _source_counts(events):
    attempted = Counter()
    admitted = Counter()
    sent = Counter()
    keys = {}
    ready = {}
    for r in events:
        k = r["section"]
        trial = r.get("trial", "proposals")
        if k in ("attempt", "proposal"):
            p = r.get("proposal", r)
            key = trial, p["rows"], p["group"], "classification" if p["classes"] else "regression"
            attempted[key] += 1
            if p["status"] == "accepted":
                admitted[key] += 1
                if k == "attempt":
                    ready[trial, p["slot"]] = key
        if k == "batch":
            for slot in r["slots"]:
                sent[ready.pop((trial, slot))] += 1
    for key in sorted(attempted):
        trial, n, group, task = key
        keys[key] = dict(
            trial=trial,
            rows=n,
            source=group,
            task=task,
            attempted=attempted[key],
            admitted=admitted[key],
            delivered=sent[key] if trial != "proposals" else None,
        )
    return list(keys.values())


def recheck(pairs, replays):
    """Match only unfinished scheduled addresses. Never rewrite the remote verdict."""

    def key(r):
        return tuple(r[k] for k in ("version", "rows", "slot", "group", "address", "classes"))

    pending = Counter(
        key(r) for r in pairs if r["section"] == "scheduled" and r["status"] == "timeout"
    )
    if not pending or pending != Counter(key(r) for r in replays):
        raise ValueError("unmatched or repeated local replay address")
    results = []
    for r in replays:
        verdict = profile.parity([r])
        if verdict["failed"] or verdict["incomplete"]:
            raise ValueError("local replay incomplete or disagrees")
        results.append(
            dict(
                slot=r["slot"],
                group=r["group"],
                address=r["address"],
                rows=r["rows"],
                classes=r["classes"],
                outcome="both_refused" if verdict["both_refused"] else "comparable",
                wall_s=r["wall"],
                peak_kib=r["peak_kib"],
                refusal=r.get("before_refused"),
                max_ks=verdict["max_ks"],
                class_gap=verdict["max_class_gap"],
                identical=r.get("identical"),
                baseline_pass=r.get("original"),
                candidate_pass=r.get("optimized"),
            )
        )
    return results


def build(out, profile_dir, soak_dir=None, replay_path=None):
    info, events = receipt.read(profile_dir, "profile")
    sections = profile.verify_all(events)
    paired = sections["parity"] + sections["scheduled"]
    summary = profile.parity(paired)
    tables = {
        "mechanisms": profile.matrix(sections["matrix"]),
        "equal": profile.equal_weight(sections["equal"]),
        "parity": profile.comparisons(paired),
        "sources": _source_counts(events),
        "profile-refusals": refusals(events),
        "packets": [info],
    }
    remaining = summary["incomplete"]
    if replay_path:
        with replay_path.open() as stream:
            tables["local-replays"] = recheck(paired, list(map(json.loads, stream)))
        remaining -= len(tables["local-replays"])
        print("Separately resolved on CPU", len(tables["local-replays"]))
    if soak_dir is not None:
        soak, stream = receipt.read(soak_dir, "soak")
        tables["packets"].append(soak)
        tables["delivery"] = delivery.verify_all(stream)
        tables["supply-refusals"] = refusals(stream)
        tables["equal-delivery"] = families.summarize(stream)
        if {r["family"] for r in tables["equal-delivery"]} != {
            r["family"] for r in tables["equal"]
        }:
            raise ValueError("missing Equal-weight family in delivery attempts")
        tables["sources"].extend(_source_counts(stream))
    out.mkdir(parents=True, exist_ok=False)
    for name, rows in tables.items():
        _write(out, name, rows)
    print("Modal comparisons", summary)
    print("Delivery cases", len(tables.get("delivery", [])))
    # Return failure for missing evidence too. Completing a timed-out
    # comparison on another machine never overwrites a Modal timeout.
    return (
        soak_dir is not None
        and not summary["failed"]
        and not remaining
        and all(r["passed"] for r in tables["delivery"])
        and all(not r["incomplete"] for k in ("mechanisms", "equal") for r in tables[k])
        and all(r["status"] == "ok" for k in ("proposal", "replay") for r in sections[k])
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--soak", type=Path)
    parser.add_argument("--replays", type=Path)
    args = parser.parse_args()
    raise SystemExit(0 if build(args.out, args.profile, args.soak, args.replays) else 1)
