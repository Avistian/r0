"""Pair two local source trees on the 80 fixed reconstructed I2 regression requests."""

import argparse
import csv
import hashlib
import json
import statistics
import subprocess
import sys
import time
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

INDICES = range(0, 240, 3)
ARMS = ("baseline", "candidate")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def worker(source, out):
    sys.path.insert(0, str(source.resolve()))
    import torch
    from produce import produce

    import r0
    from r0.modules.priors.lib.record_cost_scope import record_costs

    if Path(r0.__file__).resolve().parent != source.resolve() / "r0":
        raise RuntimeError("loaded an unexpected source tree")
    torch.set_num_threads(1)
    out.mkdir()
    print("ready", flush=True)
    for line in sys.stdin:
        index = int(line)
        start = time.monotonic()
        cpu = time.process_time()
        produce(("reference", index, out, 60, 366))
        seconds = time.monotonic() - start
        cpu = time.process_time() - cpu
        if record_costs.get() is not None:
            raise RuntimeError("retained metadata after a completed attempt")
        path = out / f"{index:05d}.json"
        row = json.loads(path.read_bytes())
        if row["index"] != index or row["classes"] != 0 or row["seed"] != 366:
            raise RuntimeError("draw schedule changed")
        if "error" not in row:
            row["npz_sha256"] = digest(path.with_suffix(".npz"))
        row.update(attempt_s=seconds, attempt_cpu_s=cpu, start=start)
        print(json.dumps(row), flush=True)


def signature(row):
    ignored = {"attempt_s", "attempt_cpu_s", "start", "seconds", "rss_kib"}
    data = {k: v for k, v in row.items() if k not in ignored}
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def describe(pairs):
    report = {}
    for key in ARMS:
        rows = [pair[key] for pair in pairs]
        good = [row for row in rows if "error" not in row]
        report[key] = dict(
            attempts=len(rows),
            outcomes=dict(Counter(row.get("error", "ok") for row in rows)),
            wall_median_s=statistics.median(r["seconds"] for r in rows),
            success_median_s=statistics.median(r["seconds"] for r in good) if good else None,
            within_target=sum(r["seconds"] <= 0.75 for r in good),
            complete_attempt_cpu_median_s=statistics.median(r["attempt_cpu_s"] for r in rows),
            complete_attempt_wall_median_s=statistics.median(r["attempt_s"] for r in rows),
            peak_rss_kib=max(r["rss_kib"] for r in rows),
        )
    matched = [pair for pair in pairs if all("error" not in pair[k] for k in ARMS)]
    report["matched_successes"] = len(matched)
    if matched:
        for clock in ("seconds", "attempt_cpu_s", "attempt_s"):
            ratios = [p["candidate"][clock] / p["baseline"][clock] for p in matched]
            report[clock] = dict(
                median_ratio=statistics.median(ratios), faster=sum(r < 1 for r in ratios)
            )
    report["max_start_skew_s"] = max(
        abs(p["candidate"]["start"] - p["baseline"]["start"]) for p in pairs
    )
    return report


def compare(baseline, candidate, out):
    out.mkdir()
    pairs = []
    with ExitStack() as stack:
        workers = {}
        for arm, source in zip(ARMS, (baseline, candidate), strict=True):
            proc = stack.enter_context(
                subprocess.Popen(
                    [sys.executable, "-B", __file__, "--worker", str(source), str(out / arm)],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    text=True,
                )
            )
            if proc.stdout.readline().strip() != "ready":
                raise RuntimeError(f"unable to load {arm}")
            workers[arm] = proc
        stream = stack.enter_context((out / "pairs.jsonl").open("x"))
        for index in INDICES:
            for proc in workers.values():
                print(index, file=proc.stdin, flush=True)
            pair = {k: json.loads(p.stdout.readline()) for k, p in workers.items()}
            pairs.append(pair)
            print(json.dumps(pair), file=stream, flush=True)
            print(index, *(round(pair[k]["seconds"], 3) for k in ARMS), flush=True)
    summary = describe(pairs)
    mismatches = []
    timeouts = []
    with (out / "times.csv").open("x") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            [
                "index",
                "baseline_s",
                "candidate_s",
                "baseline_cpu_s",
                "candidate_cpu_s",
                "result",
                "sha256",
            ]
        )
        for pair in pairs:
            a, b = (pair[k] for k in ARMS)
            result = b.get("error", "ok").split(":")[0]
            if signature(a) != signature(b):
                if any(r.get("error", "").startswith("TimeoutError:") for r in (a, b)):
                    timeouts.append(a["index"])
                    result = "timeout difference"
                else:
                    mismatches.append(a["index"])
                    result = "mismatch"
            writer.writerow(
                [
                    a["index"],
                    a["seconds"],
                    b["seconds"],
                    a["attempt_cpu_s"],
                    b["attempt_cpu_s"],
                    result,
                    signature(b),
                ]
            )
    summary.update(
        timeout_differences=timeouts,
        replay_mismatches=mismatches,
        pairs_sha256=digest(out / "pairs.jsonl"),
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if mismatches:
        raise ValueError(f"replay mismatch on {mismatches}")


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--worker":
        worker(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        for key in ("baseline", "candidate", "out"):
            parser.add_argument(key, type=Path)
        args = parser.parse_args()
        compare(args.baseline, args.candidate, args.out)
