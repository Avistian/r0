"""Emit one complete v1 task snapshot for byte comparison across isolated checkouts."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

from r0.modules import generation as g

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("out", type=Path)
args = parser.parse_args()
args.out.mkdir(exist_ok=False)
run = g.request_from_dict(
    json.loads(Path("configs/generation/dirichlet-function-converter-cpu.json").read_text())
)
run = replace(run, count=1, group_size=1)
result = g.run_generation(run, args.out / "saved")
assert result.completed == 1
item = next(iter(g.load_group(next((args.out / "saved").rglob("data-*.zip")))))
snapshot = {
    "recipe_json": item.recipe_json,
    "inputs": item.inputs.tolist(),
    "targets": item.targets.tolist(),
    "scores": item.scores.tolist(),
    "probabilities": None if item.probabilities is None else item.probabilities.tolist(),
}
(args.out / "snapshot.json").write_text(
    json.dumps(snapshot, sort_keys=True, separators=(",", ":")) + "\n"
)
