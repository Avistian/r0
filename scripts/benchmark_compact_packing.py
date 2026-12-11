"""Paired CPU timing and exact tensor comparison for scalar and direct compact input."""

import argparse
import hashlib
import json
import platform
import statistics
import subprocess
import time
from dataclasses import asdict
from pathlib import Path
from typing import TypedDict

import numpy as np
import torch

from r0.modules.delivery import read_compact_episode, read_episode, read_packed, write_episode
from r0.modules.episodes import Episode, Feature, Row, Value
from r0.modules.model import LearnerConfig, PackedInput, pack_input


class Trial(TypedDict):
    repeat: int
    path: str
    read_ms: float
    view_ms: float
    pack_ms: float
    total_ms: float
    checksum_ms: float
    verified_total_ms: float


def fixture(rows: int, features: int, seed: int, mixed: bool) -> Episode:
    rng = np.random.default_rng(seed)
    values = rng.normal(size=(rows, features))
    kinds = ("continuous", "count", "binary", "categorical", "ordinal", "timestamp")
    schema: list[Feature] = []
    columns: list[list[Value]] = []
    for j in range(features):
        kind = kinds[j % len(kinds)] if mixed else "continuous"
        if kind == "ordinal":
            schema.append(Feature(str(j), "ordinal", ("low", "middle", "high")))
        elif kind == "timestamp":
            schema.append(Feature(str(j), "timestamp", unit="ns", timezone="UTC"))
        else:
            schema.append(Feature(str(j), kind))  # pyright: ignore[reportArgumentType] -- fixed kinds above
        column: list[Value] = []
        for i in range(rows):
            value: Value = float(values[i, j])
            if kind == "count":
                value = i % 11
            elif kind == "binary":
                value = i % 2
            elif kind == "categorical":
                value = f"category-{i % 20}"
            elif kind == "ordinal":
                value = ("low", "middle", "high")[i % 3]
            elif kind == "timestamp":
                value = 10**30 + i
            column.append(None if mixed and (i + j) % 17 == 0 else value)
        columns.append(column)
    data = tuple(Row(str(i), tuple(column[i] for column in columns)) for i in range(rows))
    c = rows // 2
    targets = tuple(float(v) for v in rng.normal(size=rows))
    return Episode(
        "packing-fixture",
        "packing-fixture",
        "regression",
        tuple(schema),
        data[:c],
        targets[:c],
        data[c:],
        targets[c:],
    )


def hashes(packed: PackedInput) -> dict[str, str]:
    return {
        name: hashlib.sha256(getattr(packed, name).cpu().numpy().tobytes()).hexdigest()
        for name in ("numeric", "category", "state", "kinds", "targets")
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=21)
    parser.add_argument("--rows", type=int, default=1024)
    parser.add_argument("--features", type=int, default=64)
    args = parser.parse_args()
    if args.repeats < 3 or args.rows < 4 or args.features < 1:
        parser.error("use at least three repeats and a valid table shape")
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    config = LearnerConfig.a100(scale="pilot")
    device = torch.device("cpu")
    report: dict[str, object] = {
        "source_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "config": asdict(config),
        "rows": args.rows,
        "features": args.features,
        "repeats": args.repeats,
        "scope": "Warm local files; imports/fixture creation excluded. Includes NPZ decode, full "
        "carrier validation, context fitting and CPU tensors. Inventory hash measured "
        "separately; output retirement is outside the timing boundary. "
        "No GPU/production throughput claim.",
    }
    digest = hashlib.sha256()
    for source in sorted(Path("src").rglob("*.py")):
        digest.update(source.as_posix().encode() + b"\0" + source.read_bytes())
    report["implementation_sha256"] = digest.hexdigest()
    report["driver_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    report["git_status"] = subprocess.check_output(["git", "status", "--porcelain"], text=True)
    cases: list[dict[str, object]] = []
    for mixed in (False, True):
        name = "mixed" if mixed else "continuous"
        path = args.out / f"{name}.npz"
        write_episode(path, fixture(args.rows, args.features, 33, mixed), available_bytes=2**30)
        reference = pack_input(read_episode(path).predictor_view(), config, device)
        expected = hashes(reference)
        actual = read_packed(path, config, device)
        assert hashes(actual) == expected
        assert actual.record == reference.record
        trials: list[Trial] = []
        for repeat in range(args.repeats):
            for fast in (False, True) if repeat % 2 == 0 else (True, False):
                start = time.perf_counter()
                episode = read_compact_episode(path) if fast else read_episode(path)
                decoded = time.perf_counter()
                view = episode.predictor_view()
                viewed = time.perf_counter()
                packed = pack_input(view, config, device)
                ended = time.perf_counter()
                assert hashes(packed) == expected
                assert packed.record == reference.record
                hash_start = time.perf_counter()
                with path.open("rb") as handle:
                    hashlib.file_digest(handle, "sha256")
                hashed = time.perf_counter()
                trials.append(
                    {
                        "repeat": repeat,
                        "path": "compact" if fast else "scalar",
                        "read_ms": (decoded - start) * 1000,
                        "view_ms": (viewed - decoded) * 1000,
                        "pack_ms": (ended - viewed) * 1000,
                        "total_ms": (ended - start) * 1000,
                        "checksum_ms": (hashed - hash_start) * 1000,
                        "verified_total_ms": (ended - start + hashed - hash_start) * 1000,
                    }
                )
                # Retire prior outputs outside the next path's timing boundary.
                del episode, view, packed
        medians = {
            kind: statistics.median(t["total_ms"] for t in trials if t["path"] == kind)
            for kind in ("scalar", "compact")
        }
        cases.append(
            {
                "case": name,
                "tensor_hashes": expected,
                "records_equal": True,
                "median_ms": medians,
                "trials": trials,
            }
        )
        print(name, medians)
    report["cases"] = cases
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
