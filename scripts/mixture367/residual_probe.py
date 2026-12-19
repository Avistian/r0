"""Measure where the v2 branch loses query differences on synthetic training examples."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median

import torch

from r0.modules import model, training

from .similarity_screen import PINS, TASKS, episode, split


def spread(rows):
    """RMS query variation after normalizing each row as in the v2 head."""
    normalized = torch.nn.functional.layer_norm(rows, (rows.shape[-1],))
    return float(normalized.var(dim=0, unbiased=False).mean().sqrt())


@torch.inference_mode()
def measure(learner, view):
    c = view.context_count
    stats = {}

    def before(module, inputs):
        stats["before_icl"] = spread(inputs[0][c:])

    def after(module, inputs, output):
        stats[f"block_{len(stats)}"] = spread(output[c:])

    def correction(module, inputs, output):
        if view.classes:
            logits = output[:, : len(view.classes)]
            residual = logits - logits.mean(-1, keepdim=True)
        else:
            residual = output.sort(dim=-1).values[:, 9:10]
        stats["correction_sd"] = float(residual.var(dim=0, unbiased=False).mean().sqrt())
        stats["correction_rms"] = float(residual.square().mean().sqrt())

    head = learner.class_output if view.classes else learner.regression_output
    handles = [
        learner.icl[0].register_forward_pre_hook(before),
        head.register_forward_hook(correction),
    ]
    handles.extend(block.register_forward_hook(after) for block in learner.icl)
    try:
        prediction = learner(view)
        values = prediction.values
        if not view.classes:
            values = (values - prediction.target_location) / prediction.target_scale
        stats["prediction_sd"] = float(values.var(dim=0, unbiased=False).mean().sqrt())
    finally:
        for handle in handles:
            handle.remove()
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    run = json.loads((args.run / "measurement.json").read_bytes())
    if (
        run["status"] != "COMPLETED"
        or run["arm"] != "native"
        or run["execution_profile"] != "a100-context-v2"
        or run["steps"] != 2500
        or run["publication"] != json.loads(PINS.read_bytes())["native"]
    ):
        raise ValueError("expected completed v2 Native run")
    train, _ = split(args.pool, run["seed"])
    samples = {task: [] for task in TASKS}
    for row in train:
        if row["active"] > 16:
            continue
        view, _ = episode(args.pool, row, 64)
        if len(samples[view.task_type]) < 4:
            samples[view.task_type].append((row["identity"], view))
        if all(len(group) == 4 for group in samples.values()):
            break
    if not all(len(group) == 4 for group in samples.values()):
        raise ValueError("insufficient coverage")
    result = {}
    for step in (0, 2500):
        (record,) = (r for r in run["checkpoints"] if r["step"] == step)
        path = args.run / "training/checkpoints" / Path(record["path"]).name
        if (
            hashlib.sha256((path / "manifest.json").read_bytes()).hexdigest()
            != record["manifest_sha256"]
        ):
            raise ValueError("changed manifest")
        state = training.load_checkpoint(path)
        if state["steps"] != step or state["run_id"] != run["run_id"]:
            raise ValueError("wrong checkpoint")
        learner = model.TinyLearner(
            model.LearnerConfig(**state["config"]["model"]),
            rng=torch.Generator().manual_seed(run["seed"]),
        ).eval()
        learner.load_state_dict(state["model"])
        del state
        result[step] = {}
        for task, group in samples.items():
            rows = {key: measure(learner, view) for key, view in group}
            means = {k: median(r[k] for r in rows.values()) for k in next(iter(rows.values()))}
            result[step][task] = dict(rows=rows, median=means)
            print(step, task, means, flush=True)
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
