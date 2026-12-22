"""Local CPU development review in a separate process. Never include in a training archive."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch

from r0.modules import model

from . import dev_panel, on_track, review_rules


class LocalReviewer:
    """The training session hands over one immutable copy and receives aggregate scores."""

    module = "graph_supply.dev_worker"

    def __init__(self, tables, *, threads=1):
        if type(threads) is not int or threads not in range(1, 65):
            raise ValueError("invalid review thread count")
        self.tables = Path(tables)
        self.threads = threads

    def __call__(self, path, sha, scope):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS=str(self.threads))
        res = subprocess.run(
            [
                sys.executable,
                "-m",
                self.module,
                "--tables",
                str(self.tables),
                "--snapshot",
                str(path),
                "--sha256",
                sha,
                "--scope",
                scope,
                "--threads",
                str(self.threads),
            ],
            env=env,
            check=True,
            stdout=subprocess.PIPE,
            text=True,
        )
        return json.loads(res.stdout)


def restore(snapshot, sha):
    if on_track.file_digest(snapshot) != sha:
        raise ValueError("changed review snapshot")
    record = torch.load(snapshot, map_location="cpu", weights_only=True)
    if record["weights"] != on_track.fingerprint(record["states"]):
        raise ValueError("mismatched reviewed weights")
    heads = {}
    for key, name in on_track.HEADS.items():
        cfg = model.TabICLv2Config(**record["configs"][name])
        if cfg.task != name or not cfg.v2_layout:
            raise ValueError("changed specialist identity")
        net = model.TabICLv2(cfg, rng=torch.Generator().manual_seed(35091))
        net.load_state_dict(record["states"][name], strict=True)
        heads[key] = net.eval()
    return heads


def score(tables, snapshot, sha, scope, *, observe=None):
    def emit(**kw):
        print(" ".join(f"{k}={v}" for k, v in kw.items()), file=sys.stderr, flush=True)

    begin = time.monotonic()
    heads = restore(snapshot, sha)
    result = dev_panel.evaluate(tables, heads, scope, emit=emit, observe=observe)
    result.pop("rows")
    result["seconds"] = time.monotonic() - begin
    review_rules.validate(result, scope)
    return dict(sha256=sha, scores=result)


def main(evaluate):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tables", type=Path, required=True)
    p.add_argument("--snapshot", type=Path, required=True)
    p.add_argument("--sha256", required=True)
    p.add_argument("--scope", choices=review_rules.CAPS, required=True)
    p.add_argument("--threads", type=int, choices=range(1, 65), default=1)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    result = evaluate(args.tables, args.snapshot, args.sha256, args.scope)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main(score)
