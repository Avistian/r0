"""Reproduce frozen dynamic-quality configs, including an explicit projection refusal."""

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from r0.modules import generation as g


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def requests(root: Path):
    for key in ("converted", "native", "observed", "projection-refusal"):
        path = root / ("quality-dynamic-" + key + ".json")
        yield key, g.request_from_dict(json.loads(path.read_text()))


def inspect(root: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=False)
    paths = (
        "src/r0/modules/generation/lib/quality_sources.py",
        "src/r0/modules/generation/lib/quality_retry.py",
        "src/r0/modules/generation/lib/quality_failure.py",
        "src/r0/modules/priors/lib/observation_sequence_output.py",
        "scripts/inspect_quality_dynamic.py",
    )
    source_hashes = {name: hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in paths}
    selected = list(requests(root))
    (out / "selected.json").write_text(json.dumps([key for key, _ in selected]) + "\n")
    rows: list[dict[str, Any]] = []
    for key, request in selected:
        config = out / (key + ".json")
        config.write_text(json.dumps(asdict(request), sort_keys=True, indent=2) + "\n")
        folder = out / key
        result = g.run_generation(request, folder)
        if key == "projection-refusal":
            if result.completed != 0 or result.failed != 1:
                raise ValueError("projection control did not retain the expected refusal")
            sidecar = next(folder.rglob("*-quality.json"))
            evidence = json.loads(sidecar.read_text())
            if evidence["version"] != "quality-aborted-projection-v2":
                raise ValueError("different failure from expected projection refusal")
            if g.run_generation(request, folder).attempted != 0:
                raise ValueError("refused projection resumed a hidden draw")
            rows.append(
                {
                    "key": key,
                    "completed": 0,
                    "failed": 1,
                    "sidecar_sha256": hashlib.sha256(sidecar.read_bytes()).hexdigest(),
                    "config_sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
                    "retained_attempts": len(
                        evidence["projection_candidate"]["quality_retry"]["attempts"]
                    ),
                    "reason": evidence["message"],
                    "resume_attempts": 0,
                    "trained": 0,
                }
            )
            write_receipt(out, rows, source_hashes)
            print("projection-refusal: retained current candidate, no hidden retry", flush=True)
            continue
        if result.completed != 1 or result.failed != 0:
            raise RuntimeError(f"{key}: generation failed; inspect retained run")
        archive = next(folder.rglob("*.zip"))
        task = next(g.load_group(archive))
        with g.OnlineDatasetStream(request, workers=1) as stream:
            item = next(stream)
            if task.recipe_json != item.task.recipe_json or not all(
                torch.equal(getattr(task, name), getattr(item.task, name))
                for name in ("inputs", "targets", "scores", "context_indices", "query_indices")
            ):
                raise ValueError(f"{key}: saved/online mismatch")
            stream.acknowledge(item.task_id, used_for_training=False)
            if stream.state_dict()["trained"] != 0:
                raise ValueError("inspection must not train")
        if g.run_generation(request, folder).attempted != 0:
            raise ValueError(f"{key}: resume repeated generation")
        receipt = json.loads(task.recipe_json)["quality_retry"]
        attempts: list[dict[str, Any]] = []
        for index, attempt in enumerate(receipt["attempts"]):
            stats = None if attempt["filter"] is None else attempt["filter"]["statistics"]
            attempts.append(
                {
                    "index": index,
                    "seed": attempt["source"]["seed"],
                    "coin": attempt["coin"],
                    "reason": attempt["reason"],
                    "columns": attempt["columns"],
                    "baseline_mse": None if stats is None else stats["baseline_mse"],
                    "forest_mse": None if stats is None else stats["forest_mse"],
                    "pvalue": None if stats is None else stats["pvalue"],
                }
            )
        rows.append(
            {
                "key": key,
                "accepted": receipt["accepted"],
                "exhausted": receipt["exhausted"],
                "attempts": attempts,
                "config_sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
                "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
                "saved_online_equal": True,
                "trained": 0,
                "resume_attempts": 0,
            }
        )
        write_receipt(out, rows, source_hashes)
        print(f"{key}: accepted={receipt['accepted']} attempts={len(attempts)}", flush=True)


def write_receipt(out: Path, rows: list[dict[str, Any]], source_hashes: dict[str, str]) -> None:
    (out / "receipt.json").write_text(
        json.dumps(
            {
                "version": "dynamic-quality-observations-v1",
                "rows": rows,
                "source_hashes": source_hashes,
                "scientific_benefit": "NOT_MEASURED",
            },
            sort_keys=True,
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configs", type=Path, default=Path("configs/generation"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    inspect(args.configs, args.output)
