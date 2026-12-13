"""Measure cold CPU preparation and sample Linux process-tree proportional memory."""

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

ORDER = {48: (8, 1, 4, 2), 49: (2, 4, 1, 8), 50: (4, 8, 2, 1)}


def sample(pid, root=Path("/proc")):
    queue = [str(pid)]
    seen = set()
    size = 0
    n = 0
    while queue:
        current = queue.pop()
        if current in seen:
            continue
        seen.add(current)
        folder = root / current
        try:
            for thread in (folder / "task").iterdir():
                try:
                    queue.extend((thread / "children").read_text().split())
                except (FileNotFoundError, ProcessLookupError):
                    continue
            lines = (folder / "smaps_rollup").read_text().splitlines()
        except (FileNotFoundError, ProcessLookupError):
            continue
        for line in lines:
            if line.startswith("Pss:"):
                size += int(line.split()[1]) * 1024
                n += 1
                break
    return n, size


def plan(workers):
    if workers == 0:
        return {48: (12, 8), 49: (8, 12), 50: (12, 8)}
    return ORDER if workers is None else {j: (workers,) for j in ORDER}


def run(args):
    out = args.dest
    out.mkdir()
    with (out / "scaling.csv").open("x") as stream:
        writer = None
        for j, order in plan(args.saturation).items():
            previous = None
            for workers in order:
                dest = out / f"{j}-{workers}"
                command = [
                    sys.executable,
                    str(Path(__file__).with_name("bulk_replay.py")),
                    args.sha,
                    str(args.source),
                    str(args.root),
                    str(args.numeric),
                    str(dest),
                    str(j),
                    "--workers",
                    str(workers),
                ]
                counts = []
                with subprocess.Popen(command) as child:
                    while child.poll() is None:
                        counts.append(sample(child.pid))
                        try:
                            child.wait(timeout=1)
                        except subprocess.TimeoutExpired:
                            continue
                    if child.returncode:
                        raise RuntimeError(f"replay failed for {j} at {workers}")
                data = json.loads((dest / "replay.json").read_bytes())
                if (data["block"], data["workers"], data["lock"], data["profile"]) != (
                    j,
                    workers,
                    args.sha,
                    "split",
                ) or (previous and previous != data["delivery"]):
                    raise ValueError("unmatched delivery")
                previous = data["delivery"]
                row = {k: v for k, v in data.items() if k != "seconds"}
                row.update(
                    data["seconds"],
                    samples=len(counts),
                    max_processes=max(n for n, _ in counts),
                    peak_pss_bytes=max(size for _, size in counts),
                )
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(row), lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
                stream.flush()
                print(j, workers, row["wall_s"], row["delivered_per_s"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sha")
    for name in ("source", "root", "numeric", "dest"):
        p.add_argument(name, type=Path)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--saturation", type=int, choices=(12, 16))
    group.add_argument("--repeat", action="store_const", dest="saturation", const=0)
    run(p.parse_args())
