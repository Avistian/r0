"""Compare retained network functions on one fixed input grid, without resampling tasks."""

import argparse
import csv
import hashlib
import itertools
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from r0.modules import generation as g
from r0.modules import priors as p


def run(census: Path, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=False)
    rows = json.loads((census / "records.json").read_text())
    selected = [r for r in rows if r["kind"] == "sampled" and r["family"].startswith("network:")]
    (output / "selected.json").write_text(json.dumps(selected, sort_keys=True) + "\n")
    grid = [[0.0, 0.0, 0.0]]
    for axis in range(3):
        for value in np.linspace(-2.0, 2.0, 17):
            if value != 0:
                point = [0.0, 0.0, 0.0]
                point[axis] = float(value)
                grid.append(point)
    inputs = torch.tensor(grid, dtype=torch.float64)
    with (output / "grid.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("x0", "x1", "x2"))
        writer.writerows(grid)
    responses: list[dict[str, Any]] = []
    groups: dict[tuple[str, str], list[tuple[int, np.ndarray[Any, Any]]]] = defaultdict(list)
    for row in selected:
        path = census / f"case-{row['task_id']:04d}" / "task.zip"
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["archive_sha256"]:
            raise ValueError("retained network archive checksum changed")
        task = next(g.load_group(path))
        values = p.evaluate_signal(task, inputs).detach().cpu().numpy()
        if not np.isfinite(values).all():
            raise ValueError(f"nonfinite common-grid response: task {row['task_id']}")
        groups[(row["family"], row["task_type"])].append((row["task_id"], values.reshape(-1)))
        responses.append(
            {
                "task_id": row["task_id"],
                "family": row["family"],
                "task_type": row["task_type"],
                "archive_sha256": row["archive_sha256"],
                "response": values.tolist(),
            }
        )
        (output / "responses.json").write_text(json.dumps(responses, sort_keys=True) + "\n")
    pairs: list[dict[str, Any]] = []
    summary: list[dict[str, Any]] = []
    for (family, task_type), values in sorted(groups.items()):
        start = len(pairs)
        for (left, x), (right, y) in itertools.combinations(values, 2):
            xc, yc = x - x.mean(), y - y.mean()
            denominator = float(np.linalg.norm(xc) * np.linalg.norm(yc))
            correlation = float(np.dot(xc, yc) / denominator) if denominator > 0 else None
            pairs.append(
                {
                    "family": family,
                    "task_type": task_type,
                    "left_id": left,
                    "right_id": right,
                    "coordinates": len(x),
                    "exact_equal": bool(np.array_equal(x, y)),
                    "max_absolute_difference": float(np.max(np.abs(x - y))),
                    "pearson": correlation,
                    "undefined_reason": "constant response" if correlation is None else "",
                }
            )
        actual = pairs[start:]
        summary.append(
            {
                "family": family,
                "task_type": task_type,
                "tasks": len(values),
                "requested_pairs": len(values) * (len(values) - 1) // 2,
                "compared_pairs": len(actual),
                "exact_equal_pairs": sum(r["exact_equal"] for r in actual),
                "defined_correlations": sum(r["pearson"] is not None for r in actual),
            }
        )
    with (output / "pairs.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(pairs[0]))
        writer.writeheader()
        writer.writerows(pairs)
    receipt = {
        "census_identity_sha256": hashlib.sha256(
            (census / "identity.json").read_bytes()
        ).hexdigest(),
        "census_records_sha256": hashlib.sha256((census / "records.json").read_bytes()).hexdigest(),
        "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "grid_sha256": hashlib.sha256((output / "grid.csv").read_bytes()).hexdigest(),
        "responses_sha256": hashlib.sha256((output / "responses.json").read_bytes()).hexdigest(),
        "selected_tasks": len(selected),
        "groups": summary,
        "scope": (
            "Fixed generating functions on identical 49-point input grid; raw score coordinates, "
            "not labels or Bayesian posteriors. Constant responses have undefined correlation. "
            "No fresh mechanisms, labels or fitting; archive decoding validates retained "
            "construction RNG replay. Not a source-prior-equivalence or learnability result."
        ),
    }
    (output / "receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(
        f"Compared {len(selected)} retained functions in {len(pairs)} same-family/type pairs",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--census", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.census, args.output)
