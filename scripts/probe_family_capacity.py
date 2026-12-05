"""Bounded local throughput probe; not a training mixture or diversity certificate."""

import argparse
import hashlib
import json
import platform
import time
from dataclasses import asdict
from pathlib import Path

import torch

from r0.modules import generation as g
from r0.modules import priors as p


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    results = []
    catalog = g.dataset_family_components()
    for family in ("analytic/linear", "graph/lin", "network/dense"):
        for batch in range(3):
            request = g.dataset_family_request(
                task=p.LinearRecipe(),
                shape=p.TabICLShapeOptions(
                    min_features=8,
                    max_features=8,
                    max_seq_len=64,
                    min_train_size=0.5,
                    max_train_size=0.5,
                ),
                mechanism=catalog[family]["mechanism"],
                seed=20261205,
                start=1000 + batch * 20,
                count=20,
                max_seconds=120,
                max_bytes=64 * 1024**2,
            )
            destination = args.out / family.replace("/", "-") / str(batch)
            begin = time.perf_counter()
            summary = g.run_generation(request, destination)
            elapsed = time.perf_counter() - begin
            archives = sorted(destination.glob("groups/**/*.zip"))
            loaded = [task for archive in archives for task in g.load_group(archive)]
            assert len(loaded) == summary.completed
            assert all(tuple(task.inputs.shape) == (64, 8) for task in loaded)
            digests = [
                hashlib.sha256(
                    task.inputs.numpy().tobytes() + task.targets.numpy().tobytes()
                ).hexdigest()
                for task in loaded
            ]
            result = dict(
                family=family,
                batch=batch,
                request=asdict(request),
                summary=asdict(summary),
                seconds=elapsed,
                saved=len(loaded),
                bytes=sum(path.stat().st_size for path in destination.rglob("*") if path.is_file()),
                distinct_tables=len(set(digests)),
                table_hashes=digests,
            )
            results.append(result)
            with (args.out / "batches.jsonl").open("a") as stream:
                stream.write(json.dumps(result) + "\n")
            print(
                json.dumps(
                    {k: v for k, v in result.items() if k not in ("request", "table_hashes")}
                ),
                flush=True,
            )
    (args.out / "environment.json").write_text(
        json.dumps(
            {
                "platform": platform.platform(),
                "numerical_threads": torch.get_num_threads(),
                "scope": (
                    "One worker; generation and saving timed; "
                    "imports and subsequent archive reads excluded"
                ),
                "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
