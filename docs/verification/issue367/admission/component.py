"""Isolate #366 response arithmetic from native width reduction and schedule admission."""

import hashlib
import json
import resource
import sys
import time
from pathlib import Path

from base import ADDRESS, FAMILIES, LIMITS, SIZES, launch


def measure(case):
    import numpy as np
    from robust_draws import curved

    # Full-width stress inputs only. Never count them as a native or arm admission.
    rng = np.random.default_rng(case["seed"])
    shape = case["rows"], case["features"]
    x = rng.standard_normal(shape, dtype=np.float32)
    y = rng.integers(10, size=len(x))
    started = time.monotonic()
    target = curved(x, y, ADDRESS, case["family"])
    elapsed = time.monotonic() - started
    if target.shape != y.shape or not np.isfinite(target).all():
        raise ValueError("invalid response")
    return dict(
        status="COMPLETED",
        seconds=elapsed,
        actual_shape=list(x.shape),
        target_sha256=hashlib.sha256(target.tobytes()).hexdigest(),
    )


if __name__ == "__main__":
    if sys.argv[1] == "--worker":
        try:
            result = measure(json.loads(sys.argv[2]))
        except ValueError as exc:
            result = dict(status="REFUSED", error=f"{type(exc).__name__}: {exc}")
        print(
            json.dumps(
                dict(
                    **result,
                    peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                )
            )
        )
    else:
        folder = Path(sys.argv[1])
        folder.mkdir()
        for i, (rows, width) in enumerate(SIZES):
            for j, family in enumerate(FAMILIES[1:]):
                for k, limits in enumerate(LIMITS):
                    case = dict(
                        family=family,
                        rows=rows,
                        features=width,
                        limits=limits,
                        rss_bytes=(2 + k * 2) * 2**30,
                        seed=367,
                    )
                    result = launch(case, None, worker=__file__)
                    name = f"{i * 14 + j * 2 + k:03}"
                    (folder / f"{name}.json").write_text(json.dumps(result, sort_keys=True))
                    print(name, family, result["status"], flush=True)
