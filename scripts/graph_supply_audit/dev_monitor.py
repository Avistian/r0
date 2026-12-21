"""One small untrained local fixture. No training, network, GPU or model selection."""

import argparse
import json
import time
from pathlib import Path

import torch
from architecture35 import train
from graph_supply import dev_worker, fixed_probe, on_track, review_rules

from r0.modules import model


def write(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, sort_keys=True, allow_nan=False, indent=2)
        stream.write("\n")


def fixture():
    # The independent CPU profile is for testing plumbing, not measuring model quality.
    net = train.networks(train.Recipe("tabicl", 36701, "cpu", 5000, "muon"))
    heads = {True: net.classification, False: net.regression}
    fp = on_track.fingerprint({name: heads[k].state_dict() for k, name in on_track.HEADS.items()})
    return net, heads, fp


def exercise(tables, run):
    run.mkdir(parents=True, exist_ok=False)
    net, heads, fp = fixture()
    before = model.weight_fingerprint(net)
    rng = torch.get_rng_state()
    probe = fixed_probe.measure({k: fixed_probe.copy_for_probe(h) for k, h in heads.items()})
    fixed_probe.verify(probe)
    write(run / "probe.json", probe)

    def log(name, **fields):
        print(name, fields["scope"], fields["seconds"], flush=True)

    tracker = on_track.Monitor(run, "A", dev_worker.LocalReviewer(tables), log)
    path, sha = tracker.snapshot(0, heads, fp)
    for mode in review_rules.CAPS:
        start = time.monotonic()
        result = tracker.evaluate(path, sha, mode)
        elapsed = time.monotonic() - start
        write(run / f"{mode}.json", dict(mode=mode, weights=fp, elapsed=elapsed, result=result))
    if not torch.equal(rng, torch.get_rng_state()) or before != model.weight_fingerprint(net):
        raise ValueError("fixture changed the model or training RNG")


def summarize(run):
    _, _, fp = fixture()
    probe = json.loads((run / "probe.json").read_text())
    fixed_probe.verify(probe)
    grid = []
    for mode, cap in review_rules.CAPS.items():
        local = json.loads((run / f"{mode}.json").read_text())
        result = local["result"]
        review_rules.validate(result, mode)
        if (
            local["mode"] != mode
            or local["weights"] != fp
            or not result["seconds"] <= local["elapsed"] < float("inf")
        ):
            raise ValueError("mismatched fixture")
        grid.append(
            dict(
                scope=mode,
                panel=result["panel"],
                context_cap=cap,
                full_length=result["full_length"],
                full_length_relative_loss=result["full_length_relative_loss"],
                short_length_relative_loss=result.get("short_length_relative_loss"),
                datasets=result["datasets"],
                splits=result["splits"],
                queries=result["queries"],
                seconds=result["seconds"],
                with_handoff_s=local["elapsed"],
            )
        )
    return dict(
        purpose="untrained CPU fixture only",
        weights=fp,
        development=grid,
        synthetic=dict(
            panel=probe["panel"],
            questions=sum(b["count"] for b in probe["buckets"]),
            buckets=len(probe["buckets"]),
            seconds=probe["seconds"],
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", type=Path, help="Omit to summarize an existing local run.")
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.tables is not None:
        exercise(args.tables, args.run)
    write(args.out, summarize(args.run))


if __name__ == "__main__":
    main()
