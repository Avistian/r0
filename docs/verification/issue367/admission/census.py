"""Run #367 CPU admission probes through the existing isolated family benchmark."""

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[4] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import bench_family_speed as bench  # noqa: E402

SIZES = ((4096, 256), (4096, 512), (10240, 512), (25000, 512), (60000, 256), (60000, 512))
LIMITS = ("default", "production")


def cases():
    from r0.modules import generation as g

    families = g.dataset_family_components()
    if len(families) != 48 or families.keys() != g.production_family_components().keys():
        raise ValueError("review changed catalog")
    for rows, features in SIZES:
        for family in families:
            for limits in LIMITS:
                yield dict(
                    family=family,
                    rows=rows,
                    features=features,
                    limits=limits,
                    hash_only=True,
                    rss_bytes=4096 * 2**20,
                    seed=173,
                )


def run(job):
    path, case = job
    result = bench.run_case(case, 120)
    with path.open("x") as stream:
        json.dump(result, stream, sort_keys=True)
    print(path.stem, case["family"], case["limits"], result["status"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    args.out.mkdir()
    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(run, [(args.out / f"{i:03}.json", c) for i, c in enumerate(cases())]))
