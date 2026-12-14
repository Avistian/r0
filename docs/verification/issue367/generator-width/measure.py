"""Re-run the #367 catalog with an explicit wide task only above 256 columns."""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "scripts"))
import bench_family_speed as bench  # noqa: E402


def cases():
    from r0.modules import generation as g

    families = g.dataset_family_components()
    if len(families) != 48 or families.keys() != g.production_family_components().keys():
        raise ValueError("review changed catalog")
    for rows, features in (
        (4096, 256),
        (4096, 512),
        (10240, 512),
        (25000, 512),
        (60000, 256),
        (60000, 512),
    ):
        for family in families:
            for limits in ("default", "production"):
                yield dict(
                    family=family,
                    rows=rows,
                    features=features,
                    seed=173,
                    limits=limits,
                    hash_only=True,
                    rss_bytes=4096 * 2**20,
                    wide_linear=features > 256,
                )


def measure(job):
    import json

    path, case = job
    result = bench.run_case(case, 120)
    path.write_text(json.dumps(result, sort_keys=True))
    print(path.stem, case["family"], case["limits"], result["status"], flush=True)


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    folder.mkdir()
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(measure, [(folder / f"{i:03}.json", c) for i, c in enumerate(cases())]))
