"""Check the first committed pair inside an extracted, trusted local pilot archive on CPU."""

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from graph_supply import checkpoint_store, deferred
from rehearsal import runtime, worker


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=4, choices=range(1, 13))
    args = parser.parse_args()
    extracted = Path.cwd()
    root = extracted.parent
    stage = root / "step-zero"
    if stage.exists() or stage.is_symlink() or not Path(worker.__file__).is_relative_to(extracted):
        raise ValueError("use a fresh local archive and step-zero folder")
    for module in (
        "graph_supply.dev_worker",
        "graph_supply.dev_panel",
        "rehearsal.dev_metrics",
        "rehearsal.offline_review",
    ):
        if (
            module in sys.modules
            or (extracted / "scripts" / (module.replace(".", "/") + ".py")).exists()
        ):
            raise ValueError("development reviewer in training archive")
    packet = json.loads((root / "packet.json").read_bytes())
    if (packet["stage"], packet["first"], packet["cursor"], packet["tables"]) != ("A", 0, 0, 10000):
        raise ValueError("expected an initial production pilot")
    torch.set_num_threads(args.threads)
    start = time.monotonic()
    spec = worker.recipe_for(packet)
    series = worker.series_for(packet, spec)
    rows = spec.inventory("A")
    plans, pair = spec.create("A", rows, torch.device("cpu"))
    runtime.load_initial(pair, root / "initial.pt", packet["initial"], packet["initial_weights"])
    count = sum(p.numel() for w in pair.values() for p in w.trainer.net.parameters())
    print(f"stage=local_check parameters={count} weights={packet['initial_weights']}", flush=True)
    print("stage=validation source=synthetic phase=A step=0 status=starting", flush=True)
    session = runtime.Session(packet, (stage, rows, plans, pair, None), None, spec)
    session.verify_series(series)
    state = checkpoint_store._load(stage, previous=False)
    spec.check_resume("A", state)
    marker = deferred.pending(state)
    if (
        state["step"] != 0
        or state["cursor"] != 0
        or len(marker["requests"]) != 1
        or len(marker["synthetic"]) != 1
        or marker["requests"][0]["weights"] != packet["initial_weights"]
        or [scope for _, scope in deferred.scopes(marker)] != ["fast", "A"]
    ):
        raise ValueError("unexpected step-zero state")
    print(
        f"stage=local_check seconds={time.monotonic() - start:.2f} groups={len(series.groups)} "
        "processed_tables=0 review=queued",
        flush=True,
    )


if __name__ == "__main__":
    main()
