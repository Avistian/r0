"""Time the CPU model forward at representative development shapes with synthetic inputs.

The archived rehearsals held a paid worker during local review. These CPU
measurements estimate how that design would scale with model size.
They never load a dataset, a trained checkpoint or any remote resource.
"""

import argparse
import hashlib
import json
import math
import resource
import subprocess
import sys
import time
from pathlib import Path

import torch
from graph_supply import dev_panel, review_rules

from r0.modules import model


def cases():
    """Choose sizes from public descriptors only and alternate which model goes first."""
    shapes = [
        (min(60000, s.rows - review_rules.QUERIES), s.predictors, s.classes)
        for _, s in dev_panel.descriptors("C")
    ]
    full = [q for q in shapes if q[0] == 60000]
    selected = [min(full), max(full), max(q for q in shapes if q[2] == 0)]
    schedule = []
    order = ("medium", "paper")
    for s in "ABC":
        for n, f, k in selected:
            schedule.extend((s, min(n, review_rules.CAPS[s]), f, k, p) for p in order)
            order = order[::-1]
    return schedule


@torch.inference_mode()
def measure(context, features, classes, profile):
    """Allocate both heads and time one prepared batch. Peak RSS covers the whole process."""
    if profile not in ("medium", "paper") or classes not in (0, 2):
        raise ValueError("unexpected review model")
    nets = {
        label: model.TabICLv2(
            model.TabICLv2Config(profile=profile, task=task, v2_layout=True),
            rng=torch.Generator().manual_seed(35091),
        ).eval()
        for label, task in ((True, "classification"), (False, "regression"))
    }
    parameters = sum(p.numel() for net in nets.values() for p in net.parameters())
    net = nets[bool(classes)]
    rng = torch.Generator().manual_seed(3678001)
    n = context + review_rules.QUERIES
    x = torch.randn(1, n, features, generator=rng)
    y = (
        torch.randint(classes, (1, context), generator=rng)
        if classes
        else torch.randn(1, context, generator=rng)
    )
    h = hashlib.sha256()
    for data in (x, y):
        h.update(memoryview(data.numpy()).cast("B"))

    def schedule(rows):
        return model.TableSchedule(
            columns=max(1, min(64, 250000 // rows)),
            rows=256,
            recompute=False,
            pooled=True,
            packed=True,
            compact_queries=True,
        )

    # Warm the same model and objective, outside the measured interval.
    net.forward_prepared_tables(x[:, :32, :4], y[:, :16], schedule=schedule(32))
    span = schedule(n)
    before = time.monotonic()
    out = net.forward_prepared_tables(x, y, schedule=span)
    elapsed = time.monotonic() - before
    if (
        tuple(out.shape) != (1, review_rules.QUERIES, 10 if classes else 999)
        or not out.isfinite().all()
    ):
        raise ValueError("invalid review output")
    return dict(
        seconds=elapsed,
        parameters=parameters,
        input_digest=h.hexdigest(),
        peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        threads=torch.get_num_threads(),
        torch_version=str(torch.__version__),
    )


def headroom(worker, review, timeout, factor):
    """Apply a hypothetical multiplier to the observed remote review wait only.

    The launcher reserves 55 seconds for returning evidence. Its child
    stops another 35 seconds earlier. The complete worker time includes
    shutdown, so counting all other work here is conservative.
    """
    if not (
        0 < review <= worker < math.inf
        and type(timeout) is int
        and 300 <= timeout <= 12000
        and 0 < factor < math.inf
    ):
        raise ValueError("invalid review timing")
    budget = timeout - 90
    other = worker - review
    required = other + factor * review
    return dict(required=required, room=budget - required, slowdown_limit=(budget - other) / review)


def summarize(rows):
    if [tuple(r["case"]) for r in rows] != cases():
        raise ValueError("incomplete review timings")
    result = {}
    for s in "ABC":
        group = [q for q in rows if q["case"][0] == s]
        for a, b in zip(group[::2], group[1::2], strict=True):
            if a["input_digest"] != b["input_digest"] or len(a["input_digest"]) != 64:
                raise ValueError("changed synthetic input")
        if (
            any(
                x["threads"] != 4
                or not 0 < x["seconds"] < math.inf
                or x["parameters"] != {"medium": 15313369, "paper": 56097233}[x["case"][4]]
                for x in group
            )
            or len({x["torch_version"] for x in group}) != 1
        ):
            raise ValueError("inconsistent review timings")
        clocks = {
            p: sum(q["seconds"] for q in group if q["case"][4] == p) for p in ("medium", "paper")
        }
        result[s] = dict(**clocks, factor=clocks["paper"] / clocks["medium"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    option = parser.add_mutually_exclusive_group(required=True)
    option.add_argument("--out", type=Path)
    option.add_argument("--index", type=int, choices=range(len(cases())))
    args = parser.parse_args()
    if args.index is not None:
        torch.set_num_threads(4)
        case = cases()[args.index]
        print(json.dumps(dict(case=case, **measure(*case[1:])), allow_nan=False))
        return
    rows = []
    with args.out.open("x") as stream:
        for i in range(len(cases())):
            output = subprocess.check_output(
                [sys.executable, "-BP", str(Path(__file__).resolve()), "--index", str(i)], text=True
            )
            row = json.loads(output)
            rows.append(row)
            print(row["case"], row["seconds"], row["peak_kib"], flush=True)
            print(json.dumps(row, allow_nan=False), file=stream, flush=True)
    print(json.dumps(summarize(rows), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
