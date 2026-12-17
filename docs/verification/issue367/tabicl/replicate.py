"""Recompute paired statistics from the twelve local synthetic replication runs."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import fmean, median

import numpy as np
import torch
from mixture367 import mixture_schedule as schedules

from r0.modules import model

TASKS = ("binary", "multiclass", "regression")
ARMS = ("native", "history", "nine-wide", "equal-weight")
RUNS = (
    "original-a",
    "small-a",
    "tiny-original-a",
    "tiny-a",
    "original-b",
    "small-b",
    "tiny-original-b",
    "tiny-b",
    "small-long",
    "tiny-long",
    "small-v2",
    "tiny-v2",
)


def read(path):
    return json.loads(path.read_bytes())


def check_run(root, name, schedule, panel):
    run = root / name
    report = read(root / f"{name}-panel.json")
    state = torch.load(run / "checkpoint.pt", map_location="cpu", weights_only=True)
    spec = state["plan"]["spec"]
    assert spec == report["spec"]
    assert not spec.get("checkpoint_activations")
    assert spec["profile"] == ("cpu" if name.startswith("tiny") else "small")
    assert spec.get("init", "default") == ("default" if "original" in name else "labels")
    assert (
        spec["seed"]
        == spec.get("data_seed", spec["seed"])
        == (36702 if name.endswith("-b") else 36701)
    )
    assert spec.get("schedule_version", 1) == (2 if name.endswith("-v2") else 1)
    assert spec["steps"] == state["step"] == (1536 if name.endswith("-long") else 768)
    assert spec["lr"] == 0.0005
    assert spec["interval"] == 128
    assert spec["task"] == "shared"
    assert spec["mixture"] == ",".join(ARMS)
    assert spec["validation"] == 64
    assert spec["batch"] == 4
    assert spec["context"] == 96
    assert spec["queries"] == 32
    assert report["initial_fingerprint"] is None
    net = model.load_tabicl(run / "inference.npz")
    assert model.weight_fingerprint(net) == state["fingerprint"] == report["fingerprint"]
    net.load_state_dict(state["model"])
    assert model.weight_fingerprint(net) == state["fingerprint"]
    history = [json.loads(s) for s in (run / "metrics.jsonl").read_text().splitlines()]
    assert state["history"] == history
    assert [r["step"] for r in history] == list(range(0, spec["steps"] + 1, 128))
    assert read(run / "schedule.json") == schedule
    assert (
        state["plan"]["schedule_sha256"] == report["schedule_sha256"] == schedules.digest(schedule)
    )
    if name.endswith("-long"):
        parent = root / name.replace("-long", "-a")
        original = (parent / "checkpoint.pt").read_bytes()
        assert state["extensions"][-1]["checkpoint_sha256"] == hashlib.sha256(original).hexdigest()
        assert (
            (run / "metrics.jsonl").read_bytes().startswith((parent / "metrics.jsonl").read_bytes())
        )
    assert report["extra_validation_start"] == 384
    assert report["extra_validation_sha256"] == schedules.digest(panel)
    assert report["context"]["permutations"] == 3
    rows = report["context"]["rows"]
    assert [(r["identity"], r["arm"]) for r in rows] == [(r["identity"], r["arm"]) for r in panel]
    metrics = {}
    for key in ("aligned", "constant", "shuffled", "spread"):
        reduce = median if key == "spread" else fmean
        metrics[key] = [reduce(r[key] for r in rows if r["task"] == t) for t in TASKS]
    return dict(fingerprint=state["fingerprint"], **metrics), rows


def compare(rows):
    # Average the paired error differences across seeds per table before resampling.
    contrasts = {
        "original_to_labels_1930k": [("original-a", "small-a"), ("original-b", "small-b")],
        "original_to_labels_241k": [("tiny-original-a", "tiny-a"), ("tiny-original-b", "tiny-b")],
        "241k_to_1930k": [("tiny-a", "small-a"), ("tiny-b", "small-b")],
        "double_exposure_1930k": [("small-a", "small-long")],
        "double_exposure_241k": [("tiny-a", "tiny-long")],
        "241k_to_1930k_long": [("tiny-long", "small-long")],
        "241k_to_1930k_v2": [("tiny-v2", "small-v2")],
    }
    reference = rows["small-a"]
    for result in rows.values():
        for r, ref in zip(result, reference, strict=True):
            for key in ("identity", "task", "arm", "constant"):
                assert r[key] == ref[key]
    rng = np.random.default_rng(36701)
    metrics = {k: {} for k in contrasts}
    for task in TASKS:
        indices = [i for i, r in enumerate(reference) if r["task"] == task]
        draws = rng.integers(len(indices), size=(10000, len(indices)))
        for key, pairs in contrasts.items():
            differences = np.array(
                [
                    fmean(rows[a][i]["aligned"] - rows[b][i]["aligned"] for a, b in pairs)
                    for i in indices
                ]
            )
            ci = np.quantile(differences[draws].mean(1), [0.025, 0.975])
            metrics[key][task] = dict(
                mean=float(differences.mean()),
                interval=ci.tolist(),
                median=float(np.median(differences)),
                wins=int((differences > 0).sum()),
            )
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    torch.set_num_threads(1)
    plans, panels, runs, rows = {}, {}, {}, {}
    for name in RUNS:
        key = name.split("-")[-1]
        if key not in plans:
            spec = read(args.runs / f"{name}-panel.json")["spec"]
            plan = schedules.manifest(args.pool, spec)
            extra = schedules.extra_validation(args.pool, spec, plan, 704)
            assert len(extra) == 704
            panel = extra[320:]
            assert Counter(r["arm"] for r in panel) == dict.fromkeys(ARMS, 96)
            all_rows = plan["training"] + plan["validation"] + extra + plan["test"]
            assert len(all_rows) == len({r["source_sha256"] for r in all_rows})
            plans[key], panels[key] = plan, panel
        runs[name], rows[name] = check_run(args.runs, name, plans[key], panels[key])
        print(name, *(round(x, 5) for x in runs[name]["aligned"]), flush=True)
    a = plans["a"]["training"]
    assert plans["long"]["training"][: len(a)] == a
    assert [r["identity"] for r in a] == [r["identity"] for r in plans["v2"]["training"]]
    for plan in plans.values():
        for part in ("validation", "test"):
            assert [r["identity"] for r in plan[part]] == [r["identity"] for r in plans["a"][part]]
    sources = [{r["source_sha256"] for r in plans[k]["training"]} for k in ("a", "b")]
    lengths = {}
    for name in ("tiny-a", "small-a", "tiny-long", "small-long"):
        report = read(args.runs / f"{name}-length.json")
        assert report["fingerprint"] == runs[name]["fingerprint"]
        lengths[name] = [report["metrics"][t] for t in TASKS]
    result = dict(
        order=TASKS,
        length_metrics=("short", "more_context", "full", "full_constant"),
        context_length=lengths,
        counts=Counter(r["task"] for r in rows["small-a"]),
        shared_sources=len(sources[0] & sources[1]),
        schedule_sha256={k: schedules.digest(v) for k, v in plans.items()},
        panel_sha256={k: schedules.digest(v) for k, v in panels.items()},
        runs=runs,
        paired=compare(rows),
    )
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
