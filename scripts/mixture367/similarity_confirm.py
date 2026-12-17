"""Recheck the screening threshold on untouched Native tables with all 1024 queries."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from .similarity_replay import candidates
from .similarity_screen import CONFIRM, SEEDS, evaluate, split, summarize


def confirm(pool, screen):
    nets = candidates(screen)
    for seed in SEEDS:
        train, test = split(pool, seed)
        evidence = json.loads((screen / f"{seed}.json").read_bytes())
        if [r["identity"] for r in train] != evidence["train"] or [r["identity"] for r in test] != [
            r["identity"] for r in evidence["test"]
        ]:
            raise ValueError("unexpected screen split")
    _, fresh = split(pool, SEEDS[0], confirmation=True)
    if len(fresh) != CONFIRM:
        raise ValueError("short confirmation set")
    rows = evaluate(pool, fresh, nets, queries=1024)
    metrics = {key: summarize(rows, key) for key in nets if key != "kernel"}
    variants = json.loads((screen / "summary.json").read_bytes())["qualified"]
    qualified = [v for v in variants if all(metrics[f"{seed}-{v}"]["passed"] for seed in SEEDS)]
    return dict(
        status="PASS" if qualified else "HOLD",
        qualified=qualified,
        screen_sha256=hashlib.sha256((screen / "summary.json").read_bytes()).hexdigest(),
        launch_authorized=False,
        summary=metrics,
        rows=rows,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screen", required=True, type=Path)
    parser.add_argument("--pool", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    report = confirm(args.pool, args.screen)
    with args.out.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(report["status"], report["qualified"])
    return 0 if report["qualified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
