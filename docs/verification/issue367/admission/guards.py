"""Probe public construction limits separately from the family benchmark."""

import json
import sys
from pathlib import Path

from census import SIZES, bench

from r0.modules import generation as g
from r0.modules import priors as p


def check(call):
    try:
        call()
    except ValueError as exc:
        return f"{type(exc).__name__}: {exc}"
    return "CONSTRUCTED"


def measure(rows, width):
    result = dict(rows=rows, features=width)
    for version in ("linear-v1", "linear-production-v1"):
        result[version] = check(
            lambda version=version: p.LinearRecipe(
                version=version,
                rows=rows,
                features=width,
                signal_features=width,
                active_features=width,
                context_rows=rows // 2,
            )
        )
    for profile in ("revised-split", "reference", "control"):
        result[profile] = check(
            lambda profile=profile: g.TrainingMixture(
                profile,
                core="official" if profile != "control" else "reconstructed",
                rows=rows,
                context=614,
            )
        )
    return result


if __name__ == "__main__":
    root = Path(sys.argv[1])
    root.mkdir()
    probes = [measure(*size) for size in (*SIZES, (25000, 256), (20000, 256), (20001, 256))]
    (root / "guards.json").write_text(json.dumps(probes, indent=2) + "\n")
    for mode in ("default", "production"):
        case = dict(
            family="analytic/linear",
            rows=25000,
            features=256,
            limits=mode,
            seed=173,
            hash_only=True,
            rss_bytes=4096 * 2**20,
        )
        result = bench.run_case(case, 120)
        (root / f"{mode}.json").write_text(json.dumps(result, sort_keys=True) + "\n")
