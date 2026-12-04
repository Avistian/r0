"""Run duration-balanced pytest shards and verify complete, exactly-once execution."""

import argparse
import json
import os
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import pytest

DURATIONS = Path(__file__).with_name("test_shard_durations.json")
# Cheaper files are priced per test case, which keeps the record under the token limit.
RECORD_MIN_SECONDS = 10.0
SINGLE_THREAD = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}


def recorded() -> tuple[dict[str, float], float]:
    if not DURATIONS.is_file():
        return {}, 1.0
    data = json.loads(DURATIONS.read_text())
    return data["seconds"], data["unrecorded_seconds_per_test"]


def files_of(nodeids: list[str]) -> dict[str, list[str]]:
    files: dict[str, list[str]] = defaultdict(list)
    for nodeid in sorted(nodeids):
        files[nodeid.split("::", 1)[0]].append(nodeid)
    return files


def assign(nodeids: list[str], count: int) -> list[list[str]]:
    """Whole files go to the least-loaded shard, most expensive first, so module
    fixtures run once. Deterministic for a given collection and duration record."""
    files = files_of(nodeids)
    seconds, per_test = recorded()
    cost = {name: seconds.get(name, per_test * len(ids)) for name, ids in files.items()}
    loads = [0.0] * count
    shards: list[list[str]] = [[] for _ in range(count)]
    for name in sorted(files, key=lambda name: (-cost[name], name)):
        index = min(range(count), key=lambda k: (loads[k], k))
        loads[index] += cost[name]
        shards[index].extend(files[name])
    return [sorted(shard) for shard in shards]


class Shard:
    def __init__(self, index: int, count: int, out: Path):
        self.index, self.count, self.out = index, count, out
        self.collected: list[str] = []
        self.selected: list[str] = []
        self.finished: list[str] = []
        self.durations: dict[str, float] = defaultdict(float)

    @pytest.hookimpl(trylast=True)
    def pytest_collection_modifyitems(self, config: Any, items: list[Any]) -> None:
        ordered = sorted(items, key=lambda item: item.nodeid)
        self.collected = [item.nodeid for item in ordered]
        self.selected = assign(self.collected, self.count)[self.index]
        selected_ids = set(self.selected)
        config.hook.pytest_deselected(
            items=[item for item in ordered if item.nodeid not in selected_ids]
        )
        items[:] = [item for item in ordered if item.nodeid in selected_ids]

    def pytest_runtest_logreport(self, report: Any) -> None:
        self.durations[report.nodeid] += report.duration

    def pytest_runtest_logfinish(self, nodeid: str) -> None:
        self.finished.append(nodeid)

    def pytest_sessionfinish(self, session: Any, exitstatus: int) -> None:
        if not self.selected and exitstatus == pytest.ExitCode.NO_TESTS_COLLECTED:
            session.exitstatus = exitstatus = pytest.ExitCode.OK
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / f"shard-{self.index}.json").write_text(
            json.dumps(
                {
                    "index": self.index,
                    "count": self.count,
                    "collected": self.collected,
                    "selected": self.selected,
                    "finished": self.finished,
                    "exitstatus": int(exitstatus),
                    "durations": {k: round(v, 3) for k, v in self.durations.items()},
                },
                indent=2,
            )
            + "\n"
        )


def receipt_paths(root: Path, count: int) -> list[Path]:
    """Keep successful earlier shards, but never supersede a newer failed attempt."""
    flat = sorted(root.glob("shard-*.json"))
    artifacts = sorted(root.glob("test-shard-*"))
    if not artifacts:
        return flat
    if flat:
        raise ValueError("cannot mix flat receipts and workflow artifact directories")
    run_ids: set[str] = set()
    latest: dict[int, tuple[int, Path]] = {}
    for artifact in artifacts:
        match = re.fullmatch(r"test-shard-(\d+)-(\d+)-(\d+)", artifact.name)
        if match is None or not artifact.is_dir():
            raise ValueError("invalid workflow shard artifact directory")
        index, run_id, attempt = match.groups()
        shard, revision = int(index), int(attempt)
        if not 0 <= shard < count or revision < 1:
            raise ValueError("invalid shard index or workflow attempt")
        run_ids.add(run_id)
        if shard not in latest or revision > latest[shard][0]:
            latest[shard] = (revision, artifact)
        elif revision == latest[shard][0]:
            raise ValueError("duplicate shard attempt")
    if len(run_ids) != 1 or sorted(latest) != list(range(count)):
        raise ValueError("mixed workflow runs or missing shard artifacts")
    paths = []
    for index, (_, artifact) in sorted(latest.items()):
        expected = artifact / f"shard-{index}.json"
        if sorted(artifact.glob("shard-*.json")) != [expected]:
            raise ValueError("latest shard attempt has missing or extra receipts")
        paths.append(expected)
    return paths


def receipts(root: Path, count: int) -> list[dict[str, Any]]:
    records = [json.loads(path.read_text()) for path in receipt_paths(root, count)]
    if len(records) != count or sorted(r["index"] for r in records) != list(range(count)):
        raise ValueError("missing or duplicate shard receipts")
    return records


def verify(root: Path, count: int) -> int:
    records = receipts(root, count)
    expected = records[0]["collected"]
    if not expected or len(expected) != len(set(expected)):
        raise ValueError("collection must contain unique test IDs")
    selected: list[str] = []
    finished: list[str] = []
    for record in records:
        if (
            record["count"] != count
            or record["exitstatus"] != 0
            or record["collected"] != expected
            or sorted(record["finished"]) != sorted(record["selected"])
        ):
            raise ValueError("shard failed, collection changed, or tests were omitted/repeated")
        selected.extend(record["selected"])
        finished.extend(record["finished"])
    if sorted(selected) != expected or sorted(finished) != expected:
        raise ValueError("shards did not execute the complete suite exactly once")
    print(f"PASS: {len(expected)} test cases executed exactly once across {count} shards")
    return 0


def record_durations(root: Path, count: int) -> int:
    """Replace the per-file duration record with the timings in verified receipts."""
    verify(root, count)
    records = receipts(root, count)
    seconds: dict[str, float] = defaultdict(float)
    for record in records:
        for nodeid, duration in record["durations"].items():
            seconds[nodeid.split("::", 1)[0]] += duration
    files = files_of(records[0]["collected"])
    kept = {k: round(v, 1) for k, v in sorted(seconds.items()) if v >= RECORD_MIN_SECONDS}
    rest = [name for name in files if name not in kept]
    cases = sum(len(files[name]) for name in rest)
    per_test = sum(seconds[name] for name in rest) / cases if cases else 1.0
    DURATIONS.write_text(
        json.dumps(
            {
                "source": str(root),
                "unrecorded_seconds_per_test": round(per_test, 3),
                "seconds": kept,
            },
            indent=1,
        )
        + "\n"
    )
    print(f"Recorded {len(kept)} of {len(files)} files ({per_test:.3f} s per other test case)")
    return 0


def run_parallel(count: int, out: Path, pytest_args: list[str]) -> int:
    """Run every shard as a local subprocess, then verify the receipts."""
    out.mkdir(parents=True, exist_ok=True)
    for pattern in ("shard-*.json", "junit-*.xml", "shard-*.log"):
        for stale in out.glob(pattern):
            stale.unlink()
    environment = {**os.environ, **SINGLE_THREAD}
    processes: list[tuple[subprocess.Popen[bytes], Path]] = []
    for index in range(count):
        log = out / f"shard-{index}.log"
        with log.open("wb") as stream:
            command = [
                sys.executable,
                __file__,
                f"--count={count}",
                f"--index={index}",
                f"--out={out}",
                "-p",
                "no:cacheprovider",
                f"--basetemp={out / f'tmp-{index}'}",
                *pytest_args,
            ]
            process = subprocess.Popen(
                command, stdout=stream, stderr=subprocess.STDOUT, env=environment
            )
        processes.append((process, log))
    failed: list[Path] = []
    for index, (process, log) in enumerate(processes):
        code = process.wait()
        lines = log.read_text(errors="replace").splitlines()
        print(f"shard {index}: exit {code}: {lines[-1] if lines else ''}", flush=True)
        if code:
            failed.append(log)
    for log in failed:
        print(f"\n===== {log} =====")
        print("\n".join(log.read_text(errors="replace").splitlines()[-60:]))
    if failed:
        return 1
    return verify(out, count)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int)
    parser.add_argument("--index", type=int)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--parallel", action="store_true", help="run all shards locally")
    parser.add_argument("--record-durations", action="store_true")
    args, pytest_args = parser.parse_known_args()
    if args.count is None and args.parallel:
        args.count = min(os.cpu_count() or 1, 8)
    if args.count is None or not 1 <= args.count <= 32:
        parser.error("count must be between 1 and 32")
    if args.verify or args.record_durations:
        if args.index is not None or args.parallel or pytest_args:
            parser.error("verification accepts only count and out")
        return (
            record_durations(args.out, args.count)
            if args.record_durations
            else verify(args.out, args.count)
        )
    if args.parallel:
        if args.index is not None:
            parser.error("parallel runs every index")
        return run_parallel(args.count, args.out, pytest_args)
    if args.index is None or not 0 <= args.index < args.count:
        parser.error("index must be between zero and count minus one")
    args.out.mkdir(parents=True, exist_ok=True)
    return int(
        pytest.main(
            [
                *pytest_args,
                "--durations=30",
                f"--junitxml={args.out / f'junit-{args.index}.xml'}",
            ],
            plugins=[Shard(args.index, args.count, args.out)],
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
