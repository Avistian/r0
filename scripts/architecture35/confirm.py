"""Replay the network's final synthetic label intervention locally in CPU FP32."""

import argparse
import json
from pathlib import Path

import torch

from r0.modules import model

from . import audit, evaluate, frozen, monitors, stability, train


def match_start(control, contender):
    """Require every shared parameter and buffer to start identically, including dtype."""
    for key, tensor in control.items():
        if (
            key not in contender
            or tensor.dtype != contender[key].dtype
            or not torch.equal(tensor, contender[key])
        ):
            raise ValueError(f"unmatched shared initialization at {key}")


def check(gpu, cpu, fingerprint, data, *, profile="small"):
    if (
        any(cpu[k] != gpu[k] for k in ("arm", "seed", "step", "method"))
        or cpu["fingerprint"] != fingerprint
        or cpu["data"] != data
        or cpu["passed"] != stability.passes(cpu["metrics"], profile=profile)
        or gpu["passed"] != stability.passes(gpu["metrics"], profile=profile)
        or (profile == "medium" and any(r.get("monitor") != monitors.DATA for r in (gpu, cpu)))
        or cpu["passed"] != gpu["passed"]
        or not gpu["passed"]
    ):
        raise ValueError("unmatched or failed CPU confirmation")


def replay(folder, cache, out):
    torch.set_num_threads(1)
    training, result, events = audit.receipt(folder)
    recipe = train.Recipe.decode(training["packet"]["recipe"])
    expected = [r for r in events if r["stage"] == "confirmation"]
    if (
        len(expected) != 1
        or result["step"] != recipe.steps
        or recipe.method not in stability.METHODS
    ):
        raise ValueError("expected a complete repaired cell")
    net = evaluate.load(recipe, folder, recipe.steps)
    meta = frozen.verify(cache, extend=recipe.extend)
    if recipe.profile == "medium":
        metrics = stability.independent(net, cache, "cpu")
    else:
        data = frozen.read(cache / "ranks.bin", meta["data"], "cpu")
        metrics = stability.assess(net, meta, data, confirm=True)
    record = dict(
        arm=recipe.arm,
        seed=recipe.seed,
        step=recipe.steps,
        method=recipe.method,
        fingerprint=model.weight_fingerprint(net),
        data=meta["data"],
        metrics=metrics,
        passed=stability.passes(metrics, profile=recipe.profile),
        **({"monitor": monitors.DATA} if recipe.profile == "medium" else {}),
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x") as stream:
        json.dump(record, stream, allow_nan=False)
    print(json.dumps(record))
    check(
        expected[0],
        record,
        model.weight_fingerprint(net),
        training["packet"]["data"],
        profile=recipe.profile,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("folder", "cache", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    replay(**vars(parser.parse_args()))
