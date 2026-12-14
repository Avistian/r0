"""CPU shape stress test for recorded pilot addresses. Never publishes a training table."""

import argparse
import hashlib
import json
import math
import os
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory


def sample(rows, arm):
    """Select addresses before observing stress-test outcomes, including prior refusals."""
    ordered = sorted(rows, key=lambda r: hashlib.sha256(str(r["address"]).encode()).digest())
    if arm == "equal-weight":
        unique = {}
        for r in ordered:
            unique.setdefault(r["family"], r)
        if len(unique) != 48:
            raise ValueError("expected 48 families")
        return list(unique.values())
    if len(ordered) < 48:
        raise ValueError("expected at least 48 addresses")
    return ordered[:48]


def summarize(rows, width):
    if len({r["address"] for r in rows}) != len(rows):
        raise ValueError("duplicate address")
    counts = Counter()
    for r in rows:
        if not math.isfinite(r["seconds"]) or r["seconds"] <= 0:
            raise ValueError("invalid elapsed time")
        if r["status"] == "accepted" and 0 < r["active"] <= width:
            counts["exact" if r["active"] == width else "narrow"] += 1
        elif r["status"] == "refused":
            counts["refused"] += 1
        else:
            raise ValueError("invalid result")
    elapsed = math.fsum(r["seconds"] for r in rows)
    return dict(
        attempts=len(rows),
        exact=counts["exact"],
        narrow=counts["narrow"],
        refused=counts["refused"],
        seconds=elapsed,
        exact_per_second=counts["exact"] / elapsed,
    )


def stress(p, arm, original, width, folder):
    from r0.modules import delivery
    from r0.modules.generation import TrainingMixture

    class Control(TrainingMixture):
        def proposal(self, index):
            return replace(super().proposal(index), width=width)

    r = dict(original, width=width)
    i = r["address"]
    start = time.monotonic()
    active = None
    status = "refused"
    reason = None
    try:
        if arm == "equal-weight":
            table = Control("control", rows=p.ROWS, context=p.CONTEXT).draw(i)
        else:
            import prepare_pool

            p.upstream.produce((folder, i, p.ROWS, p.CONTEXT), widths=(width,) * 4)
            info = json.loads((folder / f"{i}.json").read_bytes())
            if "error" in info:
                raise ValueError(info["error"])
            active = info["active"]
            r.update(active=active, source_sha256=info["sha256"])
            x, y = prepare_pool.read_source(folder / f"{i}.npz", r)
            if r["shape"] == "ordinary" and (
                arm in p.SPLIT or (arm == "history" and r["family"] == "graph-augmented" and i % 3)
            ):
                r["signal"] = p.signal(r, x, y)
            table = p.render(arm, r, x, y)
        active = table.x.shape[1]
        if table.x.shape[0] != 4096 or table.context != 3072:
            raise ValueError("incorrect split")
        if not table.accepted:
            raise ValueError(table.reason)
        delivery.write_episode(folder / "stress.npz", table.episode(), available_bytes=2**28)
        status = "accepted"
    except (ValueError, RuntimeError, ArithmeticError, TimeoutError) as error:
        reason = f"{type(error).__name__}: {error}"
    return dict(
        address=i,
        family=r["family"],
        requested=width,
        active=active,
        status=status,
        reason=reason,
        seconds=time.monotonic() - start,
    )


def main():
    import pilot_recipe as p
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--width", type=int, choices=(256, 512), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get("PYTHONHASHSEED") != "0" or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        parser.error("set PYTHONHASHSEED=0 and CUDA_VISIBLE_DEVICES=''")
    torch.set_num_threads(1)
    raw = args.receipt.read_bytes()
    if hashlib.sha256(raw).hexdigest() != args.sha256:
        raise ValueError("receipt digest mismatch")
    meta = json.loads(raw)
    arm = meta["arm"]
    ledger = args.receipt.with_name("ledger.jsonl").read_bytes()
    if (
        meta["status"] != "READY"
        or meta["recipe"] != p.recipe(arm)
        or hashlib.sha256(ledger).hexdigest() != meta["ledger_sha256"]
    ):
        raise ValueError("unverified inventory")
    if arm != "equal-weight":
        p.upstream.install(args.upstream.resolve())
    proposals = sample([json.loads(line) for line in ledger.splitlines()], arm)
    results = []
    args.out.mkdir(parents=True)
    with (args.out / "draws.jsonl").open("x") as stream:
        for original in proposals:
            with TemporaryDirectory(dir=args.out) as folder:
                result = stress(p, arm, original, args.width, Path(folder))
            print(json.dumps(result, allow_nan=False), file=stream, flush=True)
            results.append(result)
    summary = dict(
        version="width-stress-367-v1",
        arm=arm,
        receipt=args.sha256,
        width=args.width,
        **summarize(results, args.width),
    )
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(summary)


if __name__ == "__main__":
    main()
