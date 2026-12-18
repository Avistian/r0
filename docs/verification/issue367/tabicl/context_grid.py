"""Repeat all 72 designs on the same bank with context-only sampling keys."""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import context_draw as draw
import graph_pool
import matched_coverage as coverage
import matched_design as design
import matched_freeze as freeze
import matched_supply as supply
import walkthrough_inputs as inputs
import walkthrough_reference as reference
from mixture367 import typed_schedule
from official_reference import no_network


def assign(candidates):
    """Fixed provenance joins the two presentations of a common physical source."""
    by_source = defaultdict(list)
    for s in candidates:
        by_source[s.base.obs["source_sha256"]].append(s)
    chosen = []
    for group in by_source.values():
        members = {s.base.arm: s for s in group}
        if len(members) != len(group):
            raise ValueError("unexpected physical overlap within one arm")
        # A shared graph may have different labels or features in History and Nine.
        # Use the two observed contexts, independent of input order and source address.
        key = freeze.digest(sorted((arm, s.base.key) for arm, s in members.items()))
        chosen.append(members[supply.owner(key, list(members))])
    if len({s.base.key for s in chosen}) != len(chosen):
        raise ValueError("ambiguous context key across physical sources")
    return sorted(chosen, key=lambda s: s.base.key)


def overlap(original, actual):
    counts = {}
    for col, name in (("source_sha256", "sources"), ("sha256", "files")):
        x = {row[col] for row in original}
        y = {row[col] for row in actual}
        if len(x) != len(original) or len(y) != len(actual):
            raise ValueError("duplicate table in comparison")
        counts[name] = len(x & y)
    return dict(
        counts,
        same_position=sum(
            a["sha256"] == b["sha256"] for a, b in zip(original, actual, strict=True)
        ),
    )


def bank(root, pool, measured, seal, exclude):
    proof = {}
    candidates = []
    for arm in supply.ARMS:
        sources = draw.checked_bank(root, pool, arm, seal)
        home = measured / arm
        info = draw.header(arm, seal, len(sources))
        file = home / "rows.jsonl"
        sha = reference.sha(file.read_bytes())
        if json.loads((home / "receipt.json").read_bytes()) != dict(info, sha256=sha):
            raise ValueError("different context draw")
        cohort = draw.read(file, info, sources)
        if len(cohort) != len(sources):
            raise ValueError("partial arm")
        proof[arm] = dict(
            rows_sha256=sha,
            count=len(cohort),
            masked_alternatives=sum(s.changed is not None for s in cohort),
        )
        for source in cohort:
            for option in (source.base, source.changed):
                if option is None:
                    continue
                if (
                    any(option.obs[k] in exclude for k in typed_schedule.KEYS)
                    or option.original in exclude
                ):
                    raise ValueError("overlap with reserved synthetic examples")
        candidates.extend(cohort)
        print(f"checked={arm} contexts={len(cohort)}", flush=True)
    return proof, assign(candidates)


def typed_keys(folder, rows, choices):
    """The all-graph comparison includes any source excluded during bank construction."""
    keys = {c.base.original: c.base.key for c in choices if c.base.arm == "fresh"}
    for row in rows:
        if row["identity"] not in keys:
            keys[row["identity"]] = draw.selection_key(*inputs.support(folder, row)[:4])
    if {r["identity"] for r in rows} != set(keys) or len(set(keys.values())) != len(rows):
        raise ValueError("different original graph draw")
    return set(keys.values())


def checked_grid(out, chosen, original):
    raw = (out / "grid.jsonl").read_bytes()
    if not raw.endswith(b"\n") or reference.sha(raw) != chosen["grid_sha256"]:
        raise ValueError("incomplete search replay")
    rows = {r["key"]: r for r in map(json.loads, raw.splitlines())}
    if len(rows) != 72 or coverage.choose(rows) != chosen["selected"]["key"]:
        raise ValueError("different replay winner")
    first = original["key"]
    ranked = sorted(
        (r for r in rows.values() if not r["violations"]), key=lambda r: (-r["score"], r["key"])
    )
    return dict(
        eligible=len(ranked),
        grid_sha256=chosen["grid_sha256"],
        originally_selected=first,
        original_score=original["score"],
        replay_score=rows[first]["score"],
        replay_rank=next((i for i, r in enumerate(ranked, 1) if r["key"] == first), None),
        replay_violations=rows[first]["violations"],
        leaders=[dict(key=r["key"], score=r["score"]) for r in ranked[:5]],
    )


def compare(root, pool, historical, seal, measured, out):
    old = freeze.read_seal(root / "frozen", seal)
    original = old["search"]["selected"]
    _, protected = reference.load_pairs(historical)
    panels, exclude = coverage.discovery(historical, protected)
    typed = root / "typed-10000"
    receipt, rows = graph_pool.published(typed)
    if receipt["index_sha256"] != old["original_index"]:
        raise ValueError("different original graph publication")
    held = typed_schedule.monitors(json.loads((typed / "monitors.json").read_bytes()))
    reserved = {r[k] for records in held.values() for r in records for k in typed_schedule.KEYS}
    proof, sources = bank(root, pool, measured, seal, exclude | reserved)
    if len(sources) != sum(old["inputs"]["owned"].values()):
        raise ValueError("changed physical bank size")
    groups = design.split_sources(sources)
    redrawn = design.fixed(groups)
    freeze.verify_fixed(redrawn)
    controls = {k: {opt.key for opt in items} for k, (_, items) in redrawn.items()}
    controls["typed"] = typed_keys(typed, rows, sources)
    out.mkdir()
    chosen, redrawn["search"] = freeze.grid(groups, panels, controls, out)
    summary = checked_grid(out, chosen, original)
    common = {}
    for name, (index, _) in redrawn.items():
        past, _ = freeze.read_draw(root / "frozen", old, name)
        common[name] = overlap(past, index)
        freeze.write_new(out / f"{name}-index.json", index)
    if original["key"] != chosen["selected"]["key"]:
        index, _ = design.searched(groups, **original["policy"])
        common["original_policy"] = overlap(
            freeze.read_draw(root / "frozen", old, "search")[0], index
        )
        freeze.write_new(out / "original-policy-index.json", index)
    result = dict(
        diagnostic_only=True,
        split="synthetic discovery replay",
        original_seal=seal,
        context_program=reference.sha(Path(draw.__file__).read_bytes()),
        comparison_program=reference.sha(Path(__file__).read_bytes()),
        inputs=proof,
        physical_sources=len(sources),
        ownership=Counter(s.base.arm for s in sources),
        search=summary,
        overlap=common,
    )
    freeze.write_new(out / "context-replay.json", result)
    print(summary, common, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--pool", type=Path, required=True)
    p.add_argument("--bank", type=Path, required=True)
    p.add_argument("--measured", type=Path, required=True)
    p.add_argument("--seal", required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    sys.addaudithook(no_network)
    compare(args.root, args.pool, args.bank, args.seal, args.measured, args.out)
