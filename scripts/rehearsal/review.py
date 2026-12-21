"""Operator-side stage entry and extra reporting points on the same local panel."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch
from graph_supply import checkpoint_store, dev_worker, on_track, review_rules

from . import plan, runtime


def score(source, scope, review):
    sha = on_track.file_digest(source)
    snapshot = torch.load(source, map_location="cpu", weights_only=True)
    weights = on_track.fingerprint(snapshot["states"])
    out = source.parent / (scope + ".json")
    if out.exists():
        result = json.loads(out.read_bytes())
        if result["weights"] != weights or result["sha256"] != sha:
            raise ValueError("different snapshot at cached review")
    else:
        result = dict(weights=weights, **review(source, sha, scope))
    if result["sha256"] != sha or weights != snapshot["weights"]:
        raise ValueError("unbound review result")
    value = review_rules.validate(result["scores"], scope)
    if not out.exists():
        on_track._commit(out, result)
    print(f"scope={scope} sha={sha} weights={weights} loss={value:.8f}", flush=True)
    return result


def snapshot(folder, stage, parent=None):
    if parent:
        states = {key: v["model"] for key, v in parent["heads"].items()}
        step = parent["step"]
    else:
        if stage != "A":
            raise ValueError("only A can initialize from scratch")
        _, windows = plan.create("A", plan.inventory("A"), torch.device("cpu"))
        states = {
            name: windows[key].trainer.net.state_dict() for key, name in on_track.HEADS.items()
        }
        step = 0
    from r0.modules.model import TabICLv2Config

    configs = {
        name: asdict(TabICLv2Config(task=name, profile=plan.PROFILE, v2_layout=True))
        for name in states
    }
    weights = on_track.fingerprint(states)
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / "init.pt"
    if path.exists():
        old = torch.load(path, map_location="cpu", weights_only=True)
        if old["weights"] != weights or old["configs"] != configs:
            raise ValueError("different reporting weights")
    else:
        on_track._commit(
            path, dict(stage=stage, step=step, configs=configs, weights=weights, states=states)
        )
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--tables", type=Path, required=True)
    parser.add_argument("--stage", choices=plan.TARGET, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--point", type=Path, help="copy of an intermediate stage folder")
    parser.add_argument("--scope", choices=review_rules.CAPS, default="A")
    a = parser.parse_args()
    stage = a.stage
    if a.point:
        prior = checkpoint_store._load(a.point, previous=False)
        identity = prior["identity"]["classification"]["plan"]
        if identity["stage"] != stage or identity["version"] != plan.VERSION:
            raise ValueError("different reporting checkpoint")
        folder = a.root / "curve" / f"{stage}-{prior['cursor']:07}"
        scopes = (a.scope,)
    else:
        previous = "ABC"[: "ABC".index(stage)]
        shas = [checkpoint_store.latest(a.root / s)[1]["sha256"] for s in previous]
        _, prior = runtime.predecessors(a.root, stage, 0, shas)
        folder = a.root / ("initial" if not previous else "entry-" + stage)
        scopes = ("fast", stage)
    path = snapshot(folder, stage, prior)
    review = dev_worker.LocalReviewer(a.tables, threads=a.threads)
    for scope in scopes:
        score(path, scope, review)


if __name__ == "__main__":
    main()
