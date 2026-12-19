"""Scan only S1 blocks 86–93. Keep the table-level evidence in local storage."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import sklearn
from mixture367 import mixture_schedule as schedules
from mixture367 import tabicl_filter


def scan(pool, out, arms):
    source = hashlib.sha256(Path(tabicl_filter.__file__).read_bytes()).hexdigest()
    pools, publications = schedules.read_pools(pool)
    rows = schedules.eligible(pools, "shared", range(86, 94))
    out.mkdir(exist_ok=True, parents=True)
    for arm in arms:
        table = out / (arm + ".jsonl")
        start = time.monotonic()
        accepted = 0
        data = rows[arm]
        print(f"stage=filter arm={arm} tables={len(data)}", flush=True)
        with table.open("x") as stream:
            meta = dict(
                arm=arm,
                sklearn=sklearn.__version__,
                source=source,
                publication=publications[arm],
                inventory=schedules.digest(data),
            )
            print(json.dumps(meta, sort_keys=True), file=stream, flush=True)
            for i, row in enumerate(data, 1):
                item = tabicl_filter.assess(pool, row)
                accepted += int(item["accepted"])
                print(
                    json.dumps(dict(identity=row["identity"], **item), sort_keys=True),
                    file=stream,
                    flush=True,
                )
                if i % 128 == 0 or i == len(data):
                    print(
                        f"stage=filter arm={arm} measured={i}/{len(data)} accepted={accepted}"
                        f" seconds={time.monotonic() - start:.2f}",
                        flush=True,
                    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", choices=schedules.ARMS, default=schedules.ARMS)
    args = parser.parse_args()
    scan(args.pool, args.out, args.arms)
