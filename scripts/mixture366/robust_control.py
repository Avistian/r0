"""Generate matched original catalogue blocks for three new comparisons."""

import argparse
import json
import multiprocessing as mp
import warnings
from collections import defaultdict
from pathlib import Path

import torch
from catalog import evaluate
from portfolio import ledger
from produce import produce
from replicate import recipes, requested

PANELS = {36710: 32400, 36720: 36000, 36730: 39600}
SOURCE = Path(__file__).resolve().parents[2] / "docs/verification/issue366/search/weighted"


def controls(root, seed):
    groups = defaultdict(dict)
    ids = requested(recipes(SOURCE), seed)
    rows = ledger(root / str(seed) / "catalogue.jsonl")
    for i, r in zip(ids, rows, strict=True):
        if r["address"] != i or r["seed"] != seed or r["context"] != 614 or r["rows"] != 1024:
            raise ValueError("control mismatch")
        groups[r["family"], "argmax", i // 576 + 1][i % 12] = r
    if len(groups) != 10 or any(len(group) != 12 for group in groups.values()):
        raise ValueError("bad control grouping")
    return groups


def generate(root, panels=PANELS):
    torch.set_num_threads(1)
    with mp.get_context("fork").Pool(4, maxtasksperchild=100) as pool:
        for seed in panels:
            folder = root / str(seed)
            ids = requested(recipes(SOURCE), seed)
            control = folder / "control"
            control.mkdir(parents=True)
            pool.map(produce, [("control", i, control, 60, seed) for i in ids], chunksize=1)
            with (folder / "catalogue.jsonl").open("x") as f:
                for r in pool.imap(evaluate, ((folder, seed, i, "argmax") for i in ids)):
                    print(json.dumps(r, allow_nan=False), file=f)
            controls(root, seed)
            print(seed, len(ids), flush=True)


if __name__ == "__main__":
    warnings.filterwarnings("ignore", message="X does not have valid feature names")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    generate(parser.parse_args().root)
