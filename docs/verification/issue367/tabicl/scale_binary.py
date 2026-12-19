"""Generate candidate binary sources on unused factorial cells with a separate pilot."""

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import coverage_draw as draw
from mixture367 import coverage_policy as policy
from official_reference import no_network


def pilot():
    # Use one rare and one ordinary request at each width with no address reuse.
    chosen = {}
    for i in range(36864, 37248, 3):
        q = policy.request(i, 0)
        if bool(q.rate) != (q.band % 2 == int(q.rare)):
            continue
        chosen.setdefault((q.band, q.rare), i)
    if len(chosen) != 8:
        raise ValueError("pilot incomplete")
    return [chosen[k] for k in sorted(chosen)]


def requests():
    # Oversample both strata before applying the previous learnability filters.
    regular = [i for i in range(51840, 56832, 3) if not policy.request(i, 0).rare]
    rare = [i for i in range(38400, 51456, 3) if policy.request(i, 0).rare]
    if len(regular) != 832 or len(rare) != 2176:
        raise ValueError("different request schedule")
    return regular + rare


def one(index, ready, f):
    import coverage_receipt as receipt
    import matched_table as mt

    from r0.modules import delivery

    for attempt in range(128):
        req = policy.request(index, attempt)
        if req.task != "binary" or req.classes != 2:
            raise ValueError("different task")
        details, episode = draw.sample(req)
        if episode is not None:
            # Keep the stratum definition tied to the 3,072 labeled rows.
            v = episode.predictor_view()
            if len(v.classes) != 2 or v.context_count != 3072 or v.row_count != 4096:
                raise ValueError("unexpected binary task")
            count = min(v.context_targets.count(c) for c in v.classes)
            details["minority"] = count
            if not req.rare and count <= 612:
                details["reason"] = "ordinary_request_imbalanced"
                episode = None
            elif req.rare and not 32 <= count <= 612:
                raise ValueError("imbalanced request failed")
        if episode is not None:
            path = ready / (details["identity"] + ".npz")
            if path.exists() or path.is_symlink():
                raise ValueError("repeated input")
            delivery.write_episode(
                path, episode, available_bytes=32 << 20, version="compact-episode-fp32-v1"
            )
            raw = path.read_bytes()
            details.update(sha256=draw.digest(raw), size=len(raw))
            why = mt.reason(mt.decode(raw))
            if why:
                raise ValueError(f"unmatched original filters {why}")
            checks = receipt.inspect(ready.parent, details)
            if (checks["rare_windows"] == 4) != req.rare:
                raise ValueError("wrong class balance")
            details["checks"] = dict(checks)
        print(
            json.dumps(details, sort_keys=True, allow_nan=False, separators=(",", ":")),
            file=f,
            flush=True,
        )
        if episode is not None:
            return attempt + 1, details
    return 128, None


def main(args):
    import coverage_receipt as receipt
    import matched_table as mt
    import torch
    import typed_graph
    import upstream

    sys.addaudithook(no_network)
    if sys.flags.ignore_environment or os.environ.get("PYTHONHASHSEED") != "0":
        raise RuntimeError("require PYTHONHASHSEED=0")
    torch.set_num_threads(1)
    upstream.install(args.upstream.resolve())
    if not 0 <= args.part < args.parts <= 64:
        raise ValueError("invalid shard")
    jobs = (pilot() if args.pilot else requests())[args.part :: args.parts]
    info = dict(
        pilot=args.pilot,
        part=args.part,
        parts=args.parts,
        address=jobs,
        archive=upstream.ARCHIVE,
        versions=dict(
            python=sys.version.split()[0], torch=torch.__version__, numpy=policy.np.__version__
        ),
        code={
            p.name: draw.digest(p.read_bytes())
            for p in (
                Path(__file__),
                Path(policy.__file__),
                Path(typed_graph.__file__),
                Path(draw.__file__),
                Path(upstream.__file__),
                Path(receipt.__file__),
                Path(mt.__file__),
            )
        },
    )
    args.out.mkdir(exist_ok=False)
    ready = args.out / "ready"
    ready.mkdir()
    t = time.monotonic()
    with (args.out / "selection.jsonl").open("x") as f:
        print(json.dumps(info, sort_keys=True), file=f, flush=True)
        proposals = accepted = total = 0
        for n, i in enumerate(jobs, 1):
            if shutil.disk_usage(args.out).free < (384 << 20) or (
                args.volume is not None and shutil.disk_usage(args.volume).free < (2400 << 20)
            ):
                raise ValueError("insufficient free disk space")
            cnt, row = one(i, ready, f)
            proposals += cnt
            accepted += int(row is not None)
            total += 0 if row is None else row["size"]
            print(
                f"positions={n}/{len(jobs)} admitted={accepted} proposed={proposals} "
                f"bytes={total} seconds={time.monotonic() - t:.1f}",
                flush=True,
            )
    print("complete", draw.digest((args.out / "selection.jsonl").read_bytes()), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--upstream", type=Path, required=True)
    p.add_argument("--part", type=int, required=True)
    p.add_argument("--parts", type=int, required=True)
    p.add_argument("--pilot", action="store_true")
    p.add_argument(
        "--volume", type=Path, help="Also monitor the backing volume for available space"
    )
    main(p.parse_args())
