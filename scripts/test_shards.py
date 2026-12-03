"""Run deterministic pytest shards and verify complete, exactly-once execution."""

import argparse
import json
import re
from pathlib import Path
from typing import Any

import pytest


class Shard:
    def __init__(self, index: int, count: int, out: Path):
        self.index, self.count, self.out = index, count, out
        self.collected: list[str] = []
        self.selected: list[str] = []
        self.finished: list[str] = []

    @pytest.hookimpl(trylast=True)
    def pytest_collection_modifyitems(self, config: Any, items: list[Any]) -> None:
        ordered = sorted(items, key=lambda item: item.nodeid)
        self.collected = [item.nodeid for item in ordered]
        selected = ordered[self.index :: self.count]
        self.selected = [item.nodeid for item in selected]
        selected_ids = set(self.selected)
        config.hook.pytest_deselected(
            items=[item for item in ordered if item.nodeid not in selected_ids]
        )
        items[:] = selected

    def pytest_runtest_logfinish(self, nodeid: str) -> None:
        self.finished.append(nodeid)

    def pytest_sessionfinish(self, exitstatus: int) -> None:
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


def verify(root: Path, count: int) -> int:
    records = [json.loads(path.read_text()) for path in receipt_paths(root, count)]
    if len(records) != count or sorted(r["index"] for r in records) != list(range(count)):
        raise ValueError("missing or duplicate shard receipts")
    expected = records[0]["collected"]
    if not expected or len(expected) != len(set(expected)):
        raise ValueError("collection must contain unique test IDs")
    finished: list[str] = []
    for record in records:
        assigned = expected[record["index"] :: count]
        if (
            record["count"] != count
            or record["exitstatus"] != 0
            or record["collected"] != expected
            or record["selected"] != assigned
            or sorted(record["finished"]) != sorted(assigned)
        ):
            raise ValueError("shard failed, collection changed, or tests were omitted/repeated")
        finished.extend(record["finished"])
    if sorted(finished) != expected:
        raise ValueError("shards did not execute the complete suite exactly once")
    print(f"PASS: {len(expected)} test cases executed exactly once across {count} shards")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--index", type=int)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--verify", action="store_true")
    args, pytest_args = parser.parse_known_args()
    if not 1 <= args.count <= 32:
        parser.error("count must be between 1 and 32")
    if args.verify:
        if args.index is not None or pytest_args:
            parser.error("verification accepts only count and out")
        return verify(args.out, args.count)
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
