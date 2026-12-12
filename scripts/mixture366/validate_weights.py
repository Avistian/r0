"""Paired validation on new addresses, followed by a raw-bank replay of the leader."""

import argparse
import json
import multiprocessing as mp
import warnings
from collections import Counter
from pathlib import Path

from catalog import evaluate
from compare_catalog import report_panel, scheduled
from confirm import digest
from portfolio import ledger
from replay_catalog import check
from report import breadth, groups
from shortlist import assemble, blocks
from weights import MASSES, MODES


def verify(job):
    root, r = job
    if "mode" not in r:
        return check(job)
    i = r["address"]
    regenerated = evaluate((root, 36650, i, r["mode"]))
    for key in ("error", "family", "identity", "accepted", "reason", "recipe", "source", "scores"):
        if regenerated.get(key) != r.get(key):
            raise ValueError(f"mismatch {i} {key}")
    return r["family"], r["accepted"], "error" in r


def validate(root, prior, real, out):
    shortlist = json.loads((root / "search/shortlist.json").read_bytes())
    incumbent = prior / "incumbent.json"
    old = json.loads((prior / "best.json").read_bytes())
    if old["incumbent"] != digest(incumbent) or old["replacement_pct"] != 6:
        raise ValueError("prior recipe mismatch")
    for path, sha in shortlist["files"].items():
        if digest(root / "search" / path) != sha:
            raise ValueError("proposal log changed")
    plans = {"plus6": [[f, "argmax", 1] for f in old["families"]]}
    for mass in MASSES:
        for track in ("balanced", "weighted"):
            name = f"{track}{mass}"
            plan = shortlist[name]["weights"]
            if sum(w for _, _, w in plan) != mass:
                raise ValueError("mass mismatch")
            plans[name] = plan
    anchor = scheduled(root, "anchor", "anchor", 10800)
    base = scheduled(root, "incumbent", incumbent, 10800)
    panel = dict(baseline=scheduled(root, "baseline", "baseline", 10800), incumbent=base)
    banks = blocks({mode: ledger(root / f"{mode}.jsonl") for mode in MODES}, 36650)
    recipes = {}
    for name, plan in plans.items():
        panel[name] = assemble(base, banks, plan)
        recipes[name] = dict(
            incumbent=digest(incumbent), weights=plan, seed=36650, offset=10800, slot_seed=36641
        )
    report_panel(
        root,
        incumbent,
        real,
        out,
        panel,
        anchor,
        recipes,
        ["search/shortlist.json", "argmax.jsonl", "source.jsonl", "search/design.json"],
    )
    board = json.loads((out / "standings.json").read_bytes())
    name = board["leader"]
    rows = panel[name]
    if digest(out / "best.json") != board["ranking"][0]["recipe_sha256"]:
        raise ValueError("invalid leader")
    with mp.get_context("fork").Pool(5) as pool:
        receipts = list(pool.imap(verify, ((root, r) for r in rows)))
    accepted = Counter(f for f, keep, _ in receipts if keep)
    if sum(accepted.values()) != board["ranking"][0]["delivered"]:
        raise ValueError("delivery mismatch")
    groups({name: rows}, out / "families.csv", ["family"])
    audit = dict(
        leader=name,
        checked=len(receipts),
        proposed=Counter(f for f, _, _ in receipts),
        accepted=accepted,
        refusals_from_records=sum(err for _, _, err in receipts),
        breadth=breadth([r for r in rows if r["accepted"]]),
    )
    (out / "replay.json").write_text(json.dumps(audit, indent=1) + "\n")


if __name__ == "__main__":
    warnings.filterwarnings("ignore", message="X does not have valid feature names")
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "prior", "real", "out"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    validate(args.root, args.prior, args.real, args.out)
