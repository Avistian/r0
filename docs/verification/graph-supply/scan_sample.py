"""Audit only the prespecified 10,000 labeled prefixes of a 40,000-position window."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from graph_supply_audit import contexts, observation, quality
from graph_supply_audit import quality_cycle as cycle
from rebuild_sample import FIRST, PLANS, STOP, first_window
from screen_challenge import check


def prepare(plan, trace, variant, root):
    _, groups, updates, accepted, prefix = first_window(plan, trace, variant)
    jobs = {s: r for s, r in accepted.items() if FIRST <= s < STOP}
    catalog = observation.reference(root, selected=True)
    paired = quality.match(catalog, jobs)
    if set(paired) != set(range(FIRST, STOP)):
        raise ValueError("unmatched assignment")
    return groups, updates, jobs, paired, prefix


def score(folder, summary, update, jobs, paired, root):
    slots = [s for s in update["slots"] if FIRST <= s < STOP]
    if summary["tables"] != len(slots) or summary["input_sha256"] != update["input_sha256"]:
        raise ValueError("incorrect group record")
    if not slots:
        if summary["context_sha256"] is not None:
            raise ValueError("unexpected support data")
        return
    selected = dict(update, slots=slots)
    for slot, x, y, cats in cycle.samples(folder, summary, selected, jobs):
        r = jobs[slot]
        k = r["classes"]
        item = paired[slot]
        if item[2]["classes"] != k:
            raise ValueError("wrong archive class count")
        saved, matched = cycle.bank(root, item, len(y), slot)
        fresh = quality.measure(
            x, y, k, cats, support=len(y), key=cycle.key(slot, r["address"]), slot=slot
        )
        blind = check(x, y, k, cats, len(y), slot)
        a, b, meta, _ = cycle.archived(root, item)
        archived = check(a, b, k, meta, len(y), slot)
        yield dict(
            slot=slot,
            arm=r.get("mask_group", r["group"]),
            classes=k,
            rows=r["rows"],
            support=len(y),
            address=r["address"],
            origin=r.get("origin", r["address"]),
            part=r.get("part", 0),
            archived_id=item[0]["identity"],
            matched=matched,
            saved=saved,
            fresh=fresh,
            blind=blind,
            archived=archived,
        )


def summarize(rows):
    for name in ("blind", "archived"):
        for metric in ("count", "confirmed", "null", "two_level"):
            k = 0 if metric == "two_level" else 2
            levels = Counter(r[name][metric] for r in rows if r["classes"] == k)
            n = sum(levels.values())
            if n != (3334 if k else 3333):
                raise ValueError("unexpected quota")
            yield dict(
                population=name,
                metric=metric,
                tables=n,
                **{f"times_{i}": levels[i] for i in range(5)},
                affected=n - levels[0],
                majority=levels[3] + levels[4],
                mean_per_split=sum(k * n for k, n in levels.items()) / 4,
            )


def write_csv(out, name, rows):
    with (out / f"{name}.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {k: format(v, ".10g") if isinstance(v, float) else v for k, v in row.items()}
            )


def run(plan, trace, variant, root, folder, out):
    groups, updates, jobs, paired, prefix = prepare(plan, trace, variant, root)
    log = folder / "groups.jsonl"
    receipt = json.loads((folder / "receipt.json").read_bytes())
    if receipt != dict(
        variant=variant,
        plan=PLANS[variant],
        prefix=prefix,
        batches=305,
        verified=40000,
        supports=10000,
        groups=contexts.digest(log),
    ):
        raise ValueError("unmatched audit receipt")
    out.mkdir(exist_ok=False, parents=True)
    results = out / "signal.jsonl"
    seen = set()
    with results.open("x") as f:
        for index, (summary, _) in enumerate(
            zip(map(json.loads, log.read_bytes().splitlines()), groups, strict=True)
        ):
            if index != summary["gid"]:
                raise ValueError("wrong group index")
            for row in score(folder, summary, updates[index], jobs, paired, root):
                if row["slot"] in seen:
                    raise ValueError("duplicate task")
                seen.add(row["slot"])
                print(json.dumps(row, sort_keys=True, allow_nan=False), file=f)
                if len(seen) % 200 == 0 or len(seen) == 1:
                    f.flush()
                    print(f"stage=challenge samples={len(seen)}/10000", flush=True)
    if seen != set(jobs):
        raise ValueError("missing samples")
    rows = list(map(json.loads, results.read_bytes().splitlines()))
    write_csv(out, "sample-signal", cycle.summarize(rows))
    write_csv(out, "sample-permutations", list(summarize(rows)))
    write_csv(out, "sample-receipt", [dict(receipt, results=contexts.digest(results))])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "trace", "root", "folder", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--variant", choices=list(PLANS), required=True)
    run(**vars(p.parse_args()))
