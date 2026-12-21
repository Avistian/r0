"""Compare every retained continuation state with its worker events on a CPU."""

import argparse
from pathlib import Path

import torch
from architecture35 import audit, continuation, evidence, train

from r0.modules import model


def log_prefix(events, step):
    return [{k: v for k, v in e.items() if k != "elapsed"} for e in events if e["step"] <= step]


def buffers(optimizer, expected_lr):
    count = 0
    for group in optimizer.param_groups:
        if group["lr"] != expected_lr:
            raise ValueError("wrong optimizer rate")
        for p in group["params"]:
            momentum = optimizer.state.get(p, {}).get("momentum_buffer")
            if (
                momentum is None
                or momentum.shape != p.shape
                or momentum.dtype != torch.float32
                or not torch.isfinite(momentum).all()
            ):
                raise ValueError("missing or invalid optimizer momentum")
            count += 1
    if not count or count != len(optimizer.state):
        raise ValueError("unmatched optimizer matrix count")
    return count


def restore(path, run, checkpoint, events):
    saved = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    step = checkpoint["step"]
    if (
        saved["step"] != step
        or saved["recipe"] != run.recipe.record()
        or saved["counts"] != checkpoint["counts"]
        or saved["probes"] != log_prefix(events, step)
    ):
        raise ValueError("state differs from logged history")
    train.validate_probes(run.recipe, saved["probes"], step)
    for stream in (saved["rng"], saved["cuda_rng"]):
        if stream is None or stream.ndim != 1 or stream.dtype != torch.uint8 or not stream.numel():
            raise ValueError("missing random stream")
    torch.Generator().set_state(saved["rng"])
    run.net.load_state_dict(saved["weights"], strict=True)
    if model.weight_fingerprint(run.net) != checkpoint["fingerprint"]:
        raise ValueError("recovery weights differ from published worker event")
    run.optim.load_state_dict(saved["optimizer"])
    matrices = buffers(run.optim.groups["muon"], run.optim.rates(step)["muon"])
    return dict(
        arm=run.recipe.arm,
        seed=run.recipe.seed,
        step=step,
        matrices=matrices,
        reviews=len(saved["probes"]),
        weights=checkpoint["fingerprint"],
    )


def verify(folders):
    """Use a complete local result chain in chronological order. Keep interruptions visible."""
    records = []
    probes = []
    previous = None
    start = 0
    recipe = None
    for i, folder in enumerate(folders, 1):
        res, result, events = audit.receipt(folder, allow_partial=i < len(folders))
        packet = res["packet"]
        current = train.Recipe.decode(packet["recipe"])
        if (
            not current.extend
            or recipe is not None
            and current != recipe
            or packet["start"] != start
            or packet["resume"] != previous
        ):
            raise ValueError("unmatched continuation chain")
        previous = result["files"]["state.pt"]
        start = result["step"]
        recipe = current
        probes.extend(e for e in events if e["stage"] == "probe")
        checkpoints = [e for e in events if e["stage"] == "checkpoint"]
        if not checkpoints or checkpoints[-1]["step"] != start:
            raise ValueError("incomplete checkpoint sequence")
        run = train.Run(current, "cpu")
        for name, event in zip(
            ("state.pt", "previous.pt", "older.pt"), reversed(checkpoints), strict=False
        ):
            if name not in result["files"]:
                raise ValueError("missing retained checkpoint")
            row = restore(folder / name, run, event, probes)
            records.append(dict(row, segment=i, file=name, digest=result["files"][name]))
    if start != continuation.STEPS or len(records) < 3:
        raise ValueError("missing terminal recovery states")
    return sorted(records, key=lambda item: item["step"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("folders", nargs="+", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    result = verify(args.folders)
    evidence.write_csv(args.out, result)
    print("verified saved optimizer and monitor state at", [r["step"] for r in result])
