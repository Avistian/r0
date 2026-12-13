"""Measure the pinned native generator and the seven #366 response functions on CPU."""

import hashlib
import json
import os
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from census import LIMITS, SCRIPTS, SIZES

sys.path.insert(0, str(SCRIPTS / "mixture366"))
FAMILIES = (
    "native",
    "graph-augmented",
    "additive",
    "quadratic",
    "periodic",
    "soft-routing",
    "partition",
    "factor",
)
ADDRESS = 367  # Classification exercises the nontrivial graph-augmented response.
CONTEXT = 614  # #366 curved() fits its thresholds on exactly these rows.


def run_worker(case, source):
    import numpy as np
    from robust_draws import curved
    from upstream import install, produce

    rows, width = case["rows"], case["features"]
    family = case["family"]
    install(source)
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        start = time.monotonic()
        produce((root, ADDRESS, rows, CONTEXT), widths=(width,) * 4)
        info = json.loads((root / f"{ADDRESS:05}.json").read_bytes())
        if "error" in info:
            return dict(status="REFUSED", error=info["error"], seconds=info["seconds"])
        with np.load(root / f"{ADDRESS:05}.npz", allow_pickle=False) as data:
            x, y = data["x"], data["y"]
        if hashlib.sha256(x.tobytes() + y.tobytes()).hexdigest() != info["sha256"]:
            raise RuntimeError("native source mismatch")
        start_response = time.monotonic()
        if family != "native":
            y = curved(x, y, ADDRESS, family)
        elapsed = time.monotonic() - start_response
        if y.shape != (rows,) or not np.isfinite(y).all():
            raise ValueError("invalid response")
        return dict(
            status="COMPLETED",
            actual_shape=list(x.shape),
            native_sha256=info["sha256"],
            target_sha256=hashlib.sha256(y.tobytes()).hexdigest(),
            native_seconds=info["seconds"],
            response_seconds=elapsed if family != "native" else 0,
            seconds=time.monotonic() - start,
        )


def launch(case, source, worker=__file__):
    started = time.monotonic()
    peak = 0
    stop = None
    with tempfile.TemporaryFile(mode="w+") as output, tempfile.TemporaryFile(mode="w+") as errors:
        with subprocess.Popen(
            [sys.executable, worker, "--worker", json.dumps(case), str(source)],
            stdout=output,
            stderr=errors,
        ) as p:
            while p.poll() is None:
                try:
                    for line in Path(f"/proc/{p.pid}/status").read_text().splitlines():
                        if line.startswith("VmRSS:"):
                            peak = max(peak, int(line.split()[1]) * 1024)
                except FileNotFoundError:
                    pass
                if peak > case["rss_bytes"] or time.monotonic() - started > 120:
                    stop = "RSS_LIMIT" if peak > case["rss_bytes"] else "TIMEOUT"
                    p.kill()
                    break
                time.sleep(0.05)
        if stop:
            result = dict(status=stop, peak_rss_bytes=peak)
        elif p.returncode:
            errors.seek(0)
            raise RuntimeError(errors.read()[-2000:])
        else:
            output.seek(0)
            result = json.loads(output.read().splitlines()[-1])
            if result["peak_rss_bytes"] > case["rss_bytes"]:
                result["status"] = "RSS_LIMIT"
        return dict(**case, **result, process_seconds=time.monotonic() - started)


def main(source, out):
    if os.getenv("PYTHONHASHSEED") != "0":
        raise ValueError("set PYTHONHASHSEED=0")
    out.mkdir()
    for i, (rows, width) in enumerate(SIZES):
        for j, family in enumerate(FAMILIES):
            for k, limits in enumerate(LIMITS):
                case = dict(
                    family=family,
                    rows=rows,
                    features=width,
                    limits=limits,
                    rss_bytes=(2 + k * 2) * 2**30,
                    seed=3660000 + ADDRESS,
                )
                result = launch(case, source)
                dest = out / f"{i * 16 + j * 2 + k:03}.json"
                dest.write_text(json.dumps(result, sort_keys=True))
                print(dest.stem, family, result["status"], result.get("actual_shape"), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "--worker":
        try:
            r = run_worker(json.loads(sys.argv[2]), Path(sys.argv[3]))
        except ValueError as exc:
            r = dict(status="REFUSED", error=f"{type(exc).__name__}: {exc}")
        print(
            json.dumps(
                dict(**r, peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
            )
        )
    else:
        main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]))
