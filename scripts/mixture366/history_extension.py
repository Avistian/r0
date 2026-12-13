"""Reapply the exact 2,400-draw History rule to the paired extension, without tuning."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from historical_confirm import run

LOCK = "4dd1285a76ab4c6508e6978ff9a4788a54900f395c468527b7eac652df99a0f7"


def extend(args):
    jobs = []
    for block in range(48, 64):
        if (args.out / f"history{block}").exists():
            raise ValueError("use a fresh History destination")
        jobs.append(
            argparse.Namespace(
                out=args.out,
                numeric=args.numeric,
                cache=args.cache,
                openml=args.openml,
                paths=args.paths,
                block=block,
                sha=LOCK,
                concentrated=False,
                balanced=False,
                exposure=False,
                single=False,
                locked_development=False,
            )
        )
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(run, jobs))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "numeric", "cache", "openml"):
        p.add_argument(key, type=Path)
    p.add_argument("paths", nargs=3, type=Path)
    p.add_argument("--workers", type=int, default=3)
    extend(p.parse_args())
