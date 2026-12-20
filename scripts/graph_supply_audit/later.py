"""Audit contiguous long-stage windows against the fixed 50M plan on CPU."""

import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path

from graph_supply import graph, relay, variable_pool
from graph_supply.curriculum import Layout

from graph_supply_audit import curriculum, report, soak, window_budget


def identify(rows, trial, mode):
    """Choose a whole aligned chain before seeing proposals or wall times."""
    groups = [rows[i : i + 3] for i in range(0, len(rows), 3)]
    if not groups or mode not in ("initial", "heavy", "tail"):
        raise ValueError("invalid chain selection")
    if mode == "initial":
        return groups[0]
    if mode == "tail":
        return groups[-1]
    return max(
        groups, key=lambda group: sum(r["tables"] * window_budget.relative(r, trial) for r in group)
    )


def series(records, stage, workers, *, balanced=False):
    if stage not in ("B", "C") or not 1 <= len(records) <= 3:
        raise ValueError("invalid later stage chain")
    layout = Layout((49_057_200, 822_400, 120_400), 3670001)
    windows = [layout.at(r["first"]) for r in records]
    if any(w.stage != stage for w in windows):
        raise ValueError("mixed later stage chain")
    original = [w.case(recipe="C128M6", balanced=balanced) for w in windows]
    if type(workers) is not int or not 1 <= workers <= original[0].workers:
        raise ValueError("invalid worker count for long windows")
    for record, w in zip(records, windows, strict=True):
        if curriculum.measure(w, recipe="C128M6") != record:
            raise ValueError("wrong long-stage shape or version")
    return relay.Series([replace(c, workers=workers) for c in original])


def bind_balance(case, record):
    """Keep the original shape digest and bind the additional per-slot constraint."""
    if not isinstance(case, variable_pool.BalancedTall):
        raise ValueError("unbalanced training case")
    role = case.role
    roles = [role(i) for i in range(case.count)]
    key = dict(shape=record["shape_sha256"], version=case.balance_version, roles=roles)
    payload = json.dumps(key, sort_keys=True, separators=(",", ":")).encode()
    return dict(
        record,
        rare=sum(tag == "rare" for _, _, tag in roles),
        balance_version=case.balance_version,
        balance_sha256=hashlib.sha256(payload).hexdigest(),
    )


def selected(layout, audit, stage, mode, workers, *, balanced=False):
    _, trials = window_budget.inputs(audit)
    rows = window_budget.inventory(layout)[stage]
    records = identify(rows, trials[stage], mode)
    chain = series(records, stage, workers, balanced=balanced)
    if balanced:
        records = [bind_balance(c, r) for c, r in zip(chain.cases, records, strict=True)]
    return chain, records


def run(
    upstream,
    layout,
    audit,
    stage,
    mode,
    workers,
    out,
    *,
    spares=0,
    repeat=None,
    balanced=False,
    pages=None,
):
    chosen, records = selected(layout, audit, stage, mode, workers, balanced=balanced)
    if pages is not None:
        chosen = relay.Series([replace(c, pages=pages) for c in chosen.cases])
        first = chosen.cases[0]
        plan = variable_pool.check_resources(first, spares, series=chosen)
        sizes = dict(
            stage=stage,
            pages=pages,
            groups=len(chosen.groups),
            bytes=plan.size if plan else pages * first.page_bytes,
            stride=plan.stride if plan else first.page_bytes,
            private=sum(v is not None for v in plan.offsets) if plan else 0,
        )
    graph.install(upstream)
    out.mkdir(parents=True, exist_ok=False)
    report._write(out, "long-plan", records)
    if pages is not None:
        report._write(out, "long-staging", [sizes])
    path = out / "supply.jsonl.gz"
    if repeat is not None:
        ref = out / "reference"
        ref.mkdir()
        soak.audit(soak.reference_series(chosen, repeat), repeat, ref)
    helpers = soak.supply(chosen, path, spares=spares, original=repeat)
    soak.audit(chosen, path, out)
    if helpers:
        report._write(out, "long-helpers", [helpers])
    if repeat is not None:
        report._write(out, "long-match", [soak.compare(repeat, path)])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("upstream", "layout", "audit", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--stage", choices=("B", "C"), required=True)
    p.add_argument("--pages", type=int, help="Override queue depth within the stage byte limit")
    p.add_argument("--mode", choices=("initial", "heavy", "tail"), required=True)
    p.add_argument("--workers", type=int, required=True)
    p.add_argument("--spares", type=int, default=0, choices=range(5))
    p.add_argument("--repeat", type=Path)
    p.add_argument(
        "--balanced", action="store_true", help="Require the #367 typed binary minority share"
    )
    run(**vars(p.parse_args()))
