"""Reconstruct the promoted catalogue recipe from raw banks and verify each receipt."""

import argparse
import json
import multiprocessing as mp
import warnings
from collections import Counter
from pathlib import Path

from catalog import evaluate, validate
from compare_catalog import replace, scheduled
from confirm import digest
from portfolio import ledger
from response import draw


def check(job):
    root, receipt = job
    i = receipt["address"]
    if i < 576:
        fresh = evaluate((root, 36640, i))
        for key in ("error", "family", "identity", "accepted", "reason", "recipe", "source"):
            if fresh.get(key) != receipt.get(key):
                raise ValueError(f"catalogue mismatch {i} {key}")
    else:
        info, table = draw(root, i, receipt["family"], receipt["setting"])
        if (
            info["sha256"] != receipt["sha256"]
            or table.identity != receipt["identity"]
            or table.accepted != receipt["accepted"]
            or table.reason != receipt["reason"]
        ):
            raise ValueError(f"incumbent mismatch {i}")
    return receipt["family"], receipt["accepted"], "error" in receipt


def replay(root, folder):
    board = json.loads((folder / "standings.json").read_bytes())
    leader = board["leader"]
    for path, sha in board["hashes"].items():
        file = folder / Path(path).name if path.startswith("plans/") else root / path
        if digest(file) != sha:
            raise ValueError(f"ledger mismatch {path}")
    if digest(folder / "best.json") != board["hashes"][f"plans/{leader}.json"]:
        raise ValueError("leader mismatch")
    base = scheduled(root, "incumbent", folder / "incumbent.json")
    draws = ledger(root / "fresh48.jsonl")
    validate(draws, 36640)
    plan = json.loads((root / "portfolio.json").read_bytes())
    recipe = json.loads((folder / "best.json").read_bytes())
    if leader == "incumbent":
        rows = base
    else:
        count = recipe["replacement_pct"]
        if (
            recipe["families"] != plan["ranked"][:count]
            or recipe["incumbent"] != digest(folder / "incumbent.json")
            or any(recipe[k] != plan[k] for k in ("seed", "offset", "slot_seed"))
        ):
            raise ValueError("inconsistent substitutions")
        rows = replace(base, draws, plan, count)
    with mp.get_context("fork").Pool(6) as pool:
        checked = list(pool.imap(check, ((root, r) for r in rows)))
    accepted = Counter(f for f, keep, _ in checked if keep)
    errors = sum(error for _, _, error in checked)
    expected = board["ranking"][0]
    if (len(checked) - errors, sum(accepted.values())) != (
        expected["scored"],
        expected["delivered"],
    ):
        raise ValueError("leader counts differ")
    return dict(
        leader=leader,
        recipe_sha256=digest(folder / "best.json"),
        checked=len(checked),
        refusals_from_records=errors,
        observations_replayed=len(checked) - errors,
        proposed=Counter(f for f, _, _ in checked),
        accepted=accepted,
    )


if __name__ == "__main__":
    warnings.filterwarnings("ignore", message="X does not have valid feature names")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("board", type=Path)
    args = parser.parse_args()
    print(json.dumps(replay(args.root, args.board), indent=1))
