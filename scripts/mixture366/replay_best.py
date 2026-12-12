"""Re-materialize a frozen challenger and check every observed identity and decision."""

import argparse
import json
import multiprocessing as mp
from pathlib import Path

from confirm import digest
from response import draw
from screen import schedule


def check(job):
    root, job_spec, receipt = job
    i, family, setting = job_spec
    info, t = draw(root, i, family, setting)
    if (
        receipt["address"] != i
        or receipt["family"] != family
        or receipt["setting"] != setting
        or receipt["sha256"] != info["sha256"]
        or receipt["identity"] != t.identity
        or receipt["accepted"] != t.accepted
        or receipt["reason"] != t.reason
    ):
        raise ValueError(f"mismatch at address {i}")
    return int(t.accepted)


def replay(root, board, workers):
    record = json.loads((board / "standings.json").read_bytes())
    best = record["ranking"][0]
    plan = board / "best.json"
    if record["leader"] != best["name"] or digest(plan) != best["recipe_sha256"]:
        raise ValueError("leader mismatch")
    folder, profile = best["name"].split("/")
    packet = json.loads((board.parent / folder / "result.json").read_bytes())
    path = root / f"{profile}.jsonl"
    if digest(path) != packet["sha256"][path.name]:
        raise ValueError("receipt digest mismatch")
    rows = list(map(json.loads, path.read_text().splitlines()))
    offset = rows[0]["address"] - 6000
    jobs = ((root, j, r) for j, r in zip(schedule(plan, offset), rows, strict=True))
    with mp.get_context("fork").Pool(workers) as pool:
        accepted = sum(pool.imap(check, jobs))
    if (len(rows), accepted) != (best["scored"], best["delivered"]):
        raise ValueError("count mismatch")
    print(
        json.dumps(
            dict(
                profile=best["name"],
                replayed=len(rows),
                accepted=accepted,
                plan_sha256=digest(plan),
                ledger_sha256=digest(path),
            )
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("board", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    replay(args.root, args.board, args.workers)
